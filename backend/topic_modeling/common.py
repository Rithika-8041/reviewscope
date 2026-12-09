"""
Shared pieces for topic modelling: the topic-modelling vocabulary and
helpers used by both LSA and LDA.

Why a separate vocabulary?
--------------------------
The Text Mining page keeps every word (min_df=1) so nothing is hidden. Topic
models work better on a filtered vocabulary:
  * words in fewer than `min_df` reviews (typos, one-off names) add noise and
    can't define a theme shared by several reviews;
  * words in more than `max_df` of reviews (often "game" in game reviews) appear
    in every topic and blur them;
  * the user can add extra words to ignore (e.g. the product's own name).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

MIN_DOCS = 10
EXCERPT_CHARS = 220


@dataclass(frozen=True)
class TopicOptions:
    n_topics: int = 5
    ignore_words: tuple[str, ...] = field(default_factory=tuple)
    max_df: float = 0.9

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ignore_words"] = list(self.ignore_words)
        return d


class TopicError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def build_matrices(docs: list[str], opts: TopicOptions):
    """Count matrix (for LDA) and TF-IDF matrix (for LSA) over the same filtered vocabulary."""
    n = len(docs)
    if n < MIN_DOCS:
        raise TopicError(
            "too_few_reviews",
            f"Topic modelling needs at least {MIN_DOCS} distinct reviews after cleaning; this analysis has {n}.",
        )
    min_df = 2 if n >= 30 else 1
    ignore = set(opts.ignore_words)
    common = {"tokenizer": str.split, "preprocessor": None, "lowercase": False, "token_pattern": None}

    def tokenize_without_ignored(text: str) -> list[str]:
        return [t for t in text.split() if t not in ignore]

    common["tokenizer"] = tokenize_without_ignored
    try:
        count_vec = CountVectorizer(**common, min_df=min_df, max_df=opts.max_df)
        X_counts = count_vec.fit_transform(docs)
    except ValueError:
        raise TopicError(
            "vocabulary_too_small",
            "After removing rare, very common and ignored words, too few words remain to find topics. "
            "Collect more reviews or ignore fewer words.",
        )
    vocab = count_vec.get_feature_names_out()
    if len(vocab) < 3:
        raise TopicError(
            "vocabulary_too_small",
            f"Only {len(vocab)} words remain after removing rare, very common and ignored words; at least 3 are needed.",
        )
    tfidf_vec = TfidfVectorizer(**common, vocabulary=count_vec.vocabulary_)
    X_tfidf = tfidf_vec.fit_transform(docs)
    return X_counts, X_tfidf, vocab, {"min_df": min_df, "max_df": opts.max_df}


def effective_topics(requested: int, n_docs: int, n_words: int) -> int:
    """
    The number of topics the data can support: SVD needs k < min(reviews, words),
    and a topic needs at least one word of its own. Never below 2.
    """
    return max(2, min(requested, n_docs - 1, n_words - 1))


def representative(doc_scores: np.ndarray, topic: int, rows: list[dict], n: int = 3) -> list[dict]:
    """The reviews that score highest on a topic, with a short excerpt of the original text."""
    order = np.argsort(-doc_scores[:, topic], kind="stable")[:n]
    out = []
    for i in order:
        r = rows[int(i)]
        text = " ".join(r["original"].split())
        out.append(
            {
                "id": r["id"],
                "score": round(float(doc_scores[int(i), topic]), 4),
                "excerpt": text[:EXCERPT_CHARS] + ("…" if len(text) > EXCERPT_CHARS else ""),
            }
        )
    return out


def sentiment_split(dominant: np.ndarray, topic: int, ids: list[str], sentiment_by_id: dict[str, str]) -> dict | None:
    """Predicted sentiment of the reviews whose dominant topic is `topic` (None if sentiment isn't available)."""
    if not sentiment_by_id:
        return None
    members = [ids[i] for i in np.flatnonzero(dominant == topic)]
    pos = sum(1 for m in members if sentiment_by_id.get(m) == "positive")
    neg = sum(1 for m in members if sentiment_by_id.get(m) == "negative")
    return {"positive": pos, "negative": neg}
