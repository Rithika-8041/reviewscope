"""
Text preprocessing: raw scraped review -> list of clean, comparable tokens.

Why preprocess?
---------------
A model sees text as tokens. Without cleaning, "Crashes", "crashes!!!" and
"crash" are three unrelated features, links and markup add noise, and very
common words ("the", "is") drown out the words that carry opinion. Cleaning
shrinks the vocabulary so the model can pool evidence across reviews.

Pipeline (per review), in order
-------------------------------
 1. Lowercase                       "Great" == "great"
 2. Remove HTML and markup          <br>, &amp;, and Steam's BBCode such as [b] [h1] [spoiler]
 3. Remove URLs                     http://..., www....
 4. Expand negative contractions    "don't" / "dont" -> "do not"   (see NEGATION NOTE)
 5. Clean special characters        accents folded (cafe), then letters only: punctuation, digits, emoji go
 6. Collapse whitespace
 7. Tokenize                        NLTK word_tokenize; 1-letter fragments dropped
 8. Remove stopwords                NLTK English list MINUS not / no / nor / never
 9. Lemmatize                       WordNet, using each word's part of speech (crashes->crash, refunded->refund,
                                    but "is not boring" keeps "boring": see _lemma_pos)

Then, across the whole corpus:
10. Remove duplicate reviews        identical cleaned text is kept once
11. Remove empty reviews            nothing left after cleaning (emoji-only, link-only, non-English script)

NEGATION NOTE
-------------
Negations flip meaning: "not boring" vs "boring". Two traps would delete them:
  * NLTK's stopword list contains not/no/nor, and also contraction stems such
    as "don", "didn", "isn", "doesn". Splitting "don't" on the apostrophe gives
    "don" + "t", and both are stopwords, so the negation would vanish.
  * So contractions are expanded to "... not" BEFORE punctuation is removed,
    and not/no/nor/never are taken OUT of the stopword list.

Lemmatization vs stemming
-------------------------
A stemmer chops suffixes by rule ("studies" -> "studi"). A lemmatizer maps a
word to its dictionary form ("studies" -> "study"), but needs to know the word's
part of speech: as a noun "crashes" -> "crash"; WordNet defaults to noun, so
verbs like "refunded" would be left alone. We tag each review with NLTK's
perceptron POS tagger (on the full sentence, before stopwords are removed, so
the tagger sees real context) and pass the tag to the lemmatizer.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from nlp.nltk_setup import ensure_nltk_data

NEGATIONS = frozenset({"not", "no", "nor", "never"})

# --- Regular expressions -------------------------------------------------------

HTML_TAG = re.compile(r"<[^>]+>")
# Steam BBCode: [b] [/b] [h1] [url=https://...] [spoiler] [list] [*] [table] ...
BBCODE_TAG = re.compile(r"\[/?[a-z0-9*]+(?:=[^\]]*)?\]", re.I)
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
NOT_LETTER = re.compile(r"[^a-z\s]")
WHITESPACE = re.compile(r"\s+")

# Contractions: irregular ones first, then the general n't rule.
CONTRACTIONS = [
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"n't\b"), " not"),
]
# The same words typed without an apostrophe, very common in game reviews.
# ("wont" and "cant" are rare as real words; in reviews they almost always mean won't/can't.)
NO_APOSTROPHE = {
    "dont": "do not", "doesnt": "does not", "didnt": "did not", "isnt": "is not", "arent": "are not",
    "wasnt": "was not", "werent": "were not", "cant": "can not", "couldnt": "could not",
    "wouldnt": "would not", "shouldnt": "should not", "wont": "will not", "havent": "have not",
    "hasnt": "has not", "hadnt": "had not", "aint": "is not", "mustnt": "must not",
}
NO_APOSTROPHE_RE = re.compile(r"\b(" + "|".join(NO_APOSTROPHE) + r")\b")


@dataclass(frozen=True)
class CleanOptions:
    """Switches the UI exposes so students can see what each step contributes."""

    remove_stopwords: bool = True
    keep_negations: bool = True
    lemmatize: bool = True


# --- Lazily loaded NLTK resources ------------------------------------------------

@lru_cache(maxsize=2)
def _stopwords(keep_negations: bool) -> frozenset[str]:
    ensure_nltk_data()
    from nltk.corpus import stopwords

    words = set(stopwords.words("english"))
    return frozenset(words - NEGATIONS if keep_negations else words)


@lru_cache(maxsize=1)
def _lemmatizer():
    ensure_nltk_data()
    from nltk.stem import WordNetLemmatizer

    return WordNetLemmatizer()


@lru_cache(maxsize=200_000)
def _lemma(word: str, wn_pos: str) -> str:
    # WordNet strips a plural "s" whenever the shorter form is also a word, so
    # "boss" would become "bos" (the cattle genus) and "class" "clas". Words
    # ending in "ss" are not plurals of anything we care about: keep them.
    if wn_pos == "n" and word.endswith("ss"):
        return word
    return _lemmatizer().lemmatize(word, pos=wn_pos)


def _wordnet_pos(treebank_tag: str) -> str:
    """Map Penn Treebank tags (from pos_tag) to WordNet's four parts of speech."""
    if treebank_tag.startswith("J"):
        return "a"  # adjective
    if treebank_tag.startswith("V"):
        return "v"  # verb
    if treebank_tag.startswith("R"):
        return "r"  # adverb
    return "n"      # noun (also the default)


# Words after which a participle usually works as an adjective:
# "is boring", "not boring", "so disappointing", "was broken", "feels rushed".
LINKING = frozenset(
    {"is", "are", "was", "were", "be", "been", "being", "am", "seems", "seemed", "looks", "looked",
     "feels", "felt", "gets", "got", "not", "never", "so", "too", "very", "really", "pretty", "quite",
     "extremely", "incredibly", "absolutely", "kinda", "bit", "more", "most", "less", "least",
     # fragments of contractions once the apostrophe is gone: it's -> "it s", you're -> "you re", I'm -> "i m"
     "s", "re", "m"}
)


@lru_cache(maxsize=50_000)
def _has_adjective_sense(word: str) -> bool:
    from nltk.corpus import wordnet

    return bool(wordnet.synsets(word, pos=wordnet.ADJ))


def _lemma_pos(tokens: list[str], tags: list[str]) -> list[str]:
    """
    WordNet POS for each token. One correction on top of the tagger: a
    participle (VBG/VBN) that WordNet also knows as an adjective is treated as
    an adjective when it is used like one: right after a linking word ("is not
    boring") or right before a noun ("boring grind", "amazing value"). Otherwise "is not boring" would be
    lemmatized as the verb "bore", changing the meaning, and sentiment
    adjectives like "disappointing" or "broken" would be flattened.
    """
    out = []
    for i, (tok, tag) in enumerate(zip(tokens, tags)):
        pos = _wordnet_pos(tag)
        if tag in ("VBG", "VBN") and _has_adjective_sense(tok):
            after_linking = i > 0 and tokens[i - 1] in LINKING           # "is boring", "not boring"
            before_noun = i + 1 < len(tags) and tags[i + 1].startswith("NN")  # "boring grind", "amazing value"
            if after_linking or before_noun:
                pos = "a"
        out.append(pos)
    return out


# --- Individual steps (pure functions, easy to test and to trace) ----------------

def lowercase(s: str) -> str:
    return s.lower()


def remove_markup(s: str) -> str:
    s = html.unescape(s)              # &amp; -> &, &#39; -> '
    s = HTML_TAG.sub(" ", s)
    return BBCODE_TAG.sub(" ", s)


def remove_urls(s: str) -> str:
    return URL.sub(" ", s)


def expand_contractions(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'")   # curly apostrophes
    for pattern, repl in CONTRACTIONS:
        s = pattern.sub(repl, s)
    return NO_APOSTROPHE_RE.sub(lambda m: NO_APOSTROPHE[m.group(1)], s)


def clean_special_characters(s: str) -> str:
    # Fold accents (café -> cafe) so they survive the letters-only filter.
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return NOT_LETTER.sub(" ", s)


def collapse_whitespace(s: str) -> str:
    return WHITESPACE.sub(" ", s).strip()


def tokenize(s: str) -> list[str]:
    ensure_nltk_data()
    from nltk.tokenize import word_tokenize

    # 1-letter fragments ("s" from "game's") carry no meaning.
    return [t for t in word_tokenize(s) if len(t) > 1]


def pos_tags(tokens: list[str]) -> list[str]:
    ensure_nltk_data()
    from nltk import pos_tag

    return [tag for _, tag in pos_tag(tokens)] if tokens else []


# --- One review --------------------------------------------------------------------

@dataclass
class Cleaned:
    tokens: list[str]
    words_before: int
    # Token counts after the main steps, used for the corpus-level chart
    n_tokenized: int
    n_after_stopwords: int
    tokenized: list[str] = field(default_factory=list)
    after_stopwords: list[str] = field(default_factory=list)


def clean_review(raw: str, opts: CleanOptions = CleanOptions(), *, trace: list | None = None) -> Cleaned:
    """
    Run steps 1–9 on one review. If `trace` is a list, each step's output is
    appended to it as {"step", "output"} for the step-by-step viewer.
    """

    def record(step: str, output, note: str | None = None):
        if trace is not None:
            trace.append({"step": step, "output": output, "note": note})

    record("Scraped text", raw)
    s = lowercase(raw)
    record("Lowercase", s)
    s = remove_markup(s)
    record("Remove HTML and markup", s)
    s = remove_urls(s)
    record("Remove URLs", s)
    s = expand_contractions(s)
    record("Expand negative contractions", s)
    s = clean_special_characters(s)
    record("Clean special characters", s)
    s = collapse_whitespace(s)
    record("Collapse whitespace", s)

    # Tokenize, then POS-tag the FULL sequence (before stopwords and 1-letter
    # fragments go) so the tagger and the linking-word rule see real context:
    # in "it s boring" the "s" (from "it's") is what marks "boring" as an adjective.
    ensure_nltk_data()
    from nltk.tokenize import word_tokenize

    raw_tokens = word_tokenize(s)
    raw_pos = _lemma_pos(raw_tokens, pos_tags(raw_tokens)) if opts.lemmatize else ["n"] * len(raw_tokens)
    kept = [(t, g) for t, g in zip(raw_tokens, raw_pos) if len(t) > 1]   # 1-letter fragments carry no meaning
    tokens = [t for t, _ in kept]
    tags = [g for _, g in kept]
    record("Tokenize", list(tokens))
    tokenized = list(tokens)

    if opts.remove_stopwords:
        stop = _stopwords(opts.keep_negations)
        pairs = [(t, g) for t, g in zip(tokens, tags) if t not in stop]
        record(
            "Remove stopwords",
            [t for t, _ in pairs],
            "not, no, nor and never are kept" if opts.keep_negations else "negations removed too (keep_negations is off)",
        )
    else:
        pairs = list(zip(tokens, tags))
        record("Remove stopwords", [t for t, _ in pairs], "skipped (remove_stopwords is off)")
    after_stop = [t for t, _ in pairs]

    if opts.lemmatize:
        final = [_lemma(t, g) for t, g in pairs]
        record("Lemmatize", final, "WordNet lemmatizer with each word's part of speech")
    else:
        final = after_stop
        record("Lemmatize", final, "skipped (lemmatize is off)")

    return Cleaned(
        tokens=final,
        words_before=len(raw.split()),
        n_tokenized=len(tokenized),
        n_after_stopwords=len(after_stop),
        tokenized=tokenized,
        after_stopwords=after_stop,
    )


def trace_review(raw: str, opts: CleanOptions = CleanOptions()) -> list[dict]:
    steps: list[dict] = []
    clean_review(raw, opts, trace=steps)
    return steps


# --- Whole corpus ------------------------------------------------------------------

def _raw_vocab_word(w: str) -> str:
    return w.lower()


def preprocess_corpus(reviews: list, opts: CleanOptions = CleanOptions()) -> dict:
    """
    Clean every review, then drop empty and duplicate ones.

    `reviews` are scraper.models.Review objects. Returns
      {"options", "rows": [...per review...], "stats": {...}, "steps": [...corpus chart data...]}
    Rows keep removed reviews too (with a status) so the UI can show *why* a
    review disappeared.
    """
    rows: list[dict] = []
    seen_text: dict[str, str] = {}

    raw_words = 0
    raw_vocab: set[str] = set()
    tok_total = stop_total = 0
    tok_vocab: set[str] = set()
    stop_vocab: set[str] = set()

    for r in reviews:
        c = clean_review(r.text, opts)
        cleaned = " ".join(c.tokens)

        raw_words += c.words_before
        raw_vocab.update(_raw_vocab_word(w) for w in r.text.split())
        tok_total += c.n_tokenized
        stop_total += c.n_after_stopwords
        tok_vocab.update(c.tokenized)
        stop_vocab.update(c.after_stopwords)

        if not c.tokens:
            status, dup_of = "removed_empty", None
        elif cleaned in seen_text:
            status, dup_of = "removed_duplicate", seen_text[cleaned]
        else:
            status, dup_of = "kept", None
            seen_text[cleaned] = r.id

        rows.append(
            {
                "id": r.id,
                "original": r.text,
                "cleaned": cleaned,
                "tokens": c.tokens,
                "words_before": c.words_before,
                "words_after": len(c.tokens),
                "status": status,
                "duplicate_of": dup_of,
                "date": r.date,
                "source_label": r.source_label,
            }
        )

    kept = [row for row in rows if row["status"] == "kept"]
    lemma_total = sum(len(row["tokens"]) for row in rows)
    lemma_vocab = {t for row in rows for t in row["tokens"]}
    final_total = sum(row["words_after"] for row in kept)
    final_vocab = {t for row in kept for t in row["tokens"]}
    negations = sum(1 for row in kept for t in row["tokens"] if t in NEGATIONS)
    words_before_kept = sum(row["words_before"] for row in kept)

    stats = {
        "total_reviews": len(rows),
        "kept": len(kept),
        "removed_empty": sum(1 for row in rows if row["status"] == "removed_empty"),
        "removed_duplicate": sum(1 for row in rows if row["status"] == "removed_duplicate"),
        "words_before": raw_words,
        "words_after": final_total,
        "vocab_before": len(raw_vocab),
        "vocab_after": len(final_vocab),
        "avg_words_before": round(raw_words / len(rows), 1) if rows else 0,
        "avg_words_after": round(final_total / len(kept), 1) if kept else 0,
        "avg_words_before_kept": round(words_before_kept / len(kept), 1) if kept else 0,
        "negations_kept": negations,
    }
    # How the corpus shrinks through the pipeline (for the chart).
    steps = [
        {"step": "Raw text", "words": raw_words, "vocabulary": len(raw_vocab)},
        {"step": "Cleaned and tokenized", "words": tok_total, "vocabulary": len(tok_vocab)},
        {"step": "Stopwords removed", "words": stop_total, "vocabulary": len(stop_vocab)},
        {"step": "Lemmatized", "words": lemma_total, "vocabulary": len(lemma_vocab)},
        {"step": "Empty and duplicate reviews removed", "words": final_total, "vocabulary": len(final_vocab)},
    ]
    return {"options": asdict(opts), "rows": rows, "stats": stats, "steps": steps}
