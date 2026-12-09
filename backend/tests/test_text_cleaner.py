"""Tests for the preprocessing pipeline (uses the real NLTK data)."""

import pytest

from preprocessing.text_cleaner import (
    CleanOptions,
    clean_review,
    clean_special_characters,
    expand_contractions,
    preprocess_corpus,
    remove_markup,
    remove_urls,
    trace_review,
)
from scraper.models import Review


def toks(text, **opts):
    return clean_review(text, CleanOptions(**opts)).tokens


# --- individual steps ------------------------------------------------------------

def test_markup_html_entities_and_bbcode_are_removed():
    out = remove_markup("<p>Great&amp;fun</p>[h1]Verdict[/h1][url=https://x.y]link[/url][spoiler]end[/spoiler]")
    assert "<" not in out and "[" not in out and "&amp;" not in out
    assert "Great&fun" in out and "Verdict" in out and "link" in out


def test_urls_are_removed():
    assert remove_urls("see https://a.com/x?y=1 and www.b.org/page now").split() == ["see", "and", "now"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("i don't like it", "i do not like it"),
        ("it doesn’t run", "it does not run"),          # curly apostrophe
        ("i won't refund", "i will not refund"),
        ("you can't stop", "you can not stop"),
        ("dont buy, it isnt fun", "do not buy, it is not fun"),  # apostrophe-less forms
    ],
)
def test_negative_contractions_are_expanded(text, expected):
    assert expand_contractions(text) == expected


def test_special_characters_fold_accents_and_keep_letters_only():
    assert clean_special_characters("café 10/10 ★ naïve!").split() == ["cafe", "naive"]


# --- whole review ---------------------------------------------------------------------

def test_worked_example_matches_documentation():
    raw = "<p>The combat is NOT boring, but it crashes way too often!!! See https://example.com/patch-notes  Refunded after 2 hours.</p>"
    assert toks(raw) == ["combat", "not", "boring", "crash", "way", "often", "see", "refund", "hour"]


def test_negations_survive_by_default():
    assert toks("I don't like it. Never again, no thanks") == ["not", "like", "never", "no", "thanks"]


def test_negations_removed_when_option_off():
    assert toks("I don't like it", keep_negations=False) == ["like"]


def test_stopword_removal_can_be_switched_off():
    assert toks("the game is fun", remove_stopwords=False) == ["the", "game", "be", "fun"]


def test_lemmatization_uses_part_of_speech():
    assert toks("crashes crashed bugs studies") == ["crash", "crash", "bug", "study"]
    assert toks("crashes bugs", lemmatize=False) == ["crashes", "bugs"]


def test_predicative_participles_stay_adjectives():
    # "boring" after "not" is an adjective, not the verb "bore"
    assert toks("Not perfect but it isn't boring either") == ["not", "perfect", "not", "boring", "either"]
    assert toks("the story was so disappointing and the save system is broken") == [
        "story", "disappointing", "save", "system", "broken",
    ]
    # ...and before a noun (attributive use)
    assert toks("boring grind but amazing value") == ["boring", "grind", "amazing", "value"]
    # contraction fragments count as linking words: "it's" -> "it s", "you're" -> "you re"
    assert toks("it's boring and you're bored") == ["boring", "bored"]
    # ...but ordinary verb uses still lemmatize
    assert toks("I kept playing and it crashed while running smoothly") == ["keep", "playing", "crash", "run", "smoothly"]


def test_words_ending_in_ss_are_not_singularised():
    # WordNet would turn "boss" into "bos" (a genus of cattle)
    assert toks("every boss fight, the glass and the class") == ["every", "boss", "fight", "glass", "class"]
    assert toks("the bosses") == ["boss"]


def test_emoji_only_review_becomes_empty():
    assert toks("😀👍🔥 10/10") == []


def test_trace_lists_every_step_in_order():
    steps = [s["step"] for s in trace_review("Not bad!")]
    assert steps == [
        "Scraped text",
        "Lowercase",
        "Remove HTML and markup",
        "Remove URLs",
        "Expand negative contractions",
        "Clean special characters",
        "Collapse whitespace",
        "Tokenize",
        "Remove stopwords",
        "Lemmatize",
    ]
    assert trace_review("Not bad!")[-1]["output"] == ["not", "bad"]


# --- corpus ---------------------------------------------------------------------------

def review(i, text):
    return Review(id=f"r{i}", text=text, source="test")


def test_corpus_removes_duplicates_and_empties_and_counts_correctly():
    reviews = [
        review(1, "Great game, I love the combat!"),
        review(2, "GREAT game!!! I love the combat."),   # same after cleaning -> duplicate
        review(3, "👍👍👍"),                              # empty after cleaning
        review(4, "Don't buy it. Crashes constantly."),
    ]
    out = preprocess_corpus(reviews)
    status = {r["id"]: r["status"] for r in out["rows"]}
    assert status == {"r1": "kept", "r2": "removed_duplicate", "r3": "removed_empty", "r4": "kept"}
    assert out["rows"][1]["duplicate_of"] == "r1"

    s = out["stats"]
    assert (s["total_reviews"], s["kept"], s["removed_duplicate"], s["removed_empty"]) == (4, 2, 1, 1)
    assert s["words_before"] == sum(len(r.text.split()) for r in reviews)
    assert s["words_after"] == sum(r["words_after"] for r in out["rows"] if r["status"] == "kept")
    assert s["negations_kept"] == 1                      # the "not" from "don't"
    assert s["vocab_after"] < s["vocab_before"]

    words = [step["words"] for step in out["steps"]]
    assert words == sorted(words, reverse=True)          # each step only removes words
    assert out["steps"][-1]["words"] == s["words_after"]


def test_options_are_recorded():
    out = preprocess_corpus([review(1, "fine")], CleanOptions(lemmatize=False))
    assert out["options"] == {"remove_stopwords": True, "keep_negations": True, "lemmatize": False}


def test_zipped_nltk_packages_count_as_installed(tmp_path, monkeypatch):
    """wordnet/omw-1.4 stay zipped after download; they must not be re-downloaded."""
    import zipfile

    import nltk

    from nlp import nltk_setup

    corpora = tmp_path / "corpora"
    corpora.mkdir()
    with zipfile.ZipFile(corpora / "fakepkg.zip", "w") as z:
        z.writestr("fakepkg/README", "x")
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path)])
    assert nltk_setup._installed("corpora/fakepkg")
    assert not nltk_setup._installed("corpora/otherpkg")
