"""
Sentiment prediction with the trained pipeline, plus per-review explanations.

Training/prediction consistency
-------------------------------
The model was trained on text cleaned with the DEFAULT preprocessing options.
If the user re-ran preprocessing with steps switched off (to explore), the
classifier must still see default-cleaned text, otherwise its features would
not match what it learned. So `predict_rows` re-cleans with the defaults when
needed. The scraped reviews are only `transform`ed by the saved vectorizer,
never used to refit it.

Explaining a Naive Bayes decision
---------------------------------
For Multinomial NB the log-odds of "positive" over "negative" splits exactly
into a prior term plus one term per word:

    log P(pos|d) - log P(neg|d) = [log P(pos) - log P(neg)]
                                  + Σ_w x_w · [log P(w|pos) - log P(w|neg)]

where x_w is the word's TF-IDF weight in this review. Each word's term is its
contribution: positive pushes towards "positive", negative towards "negative".
`explain` returns these, so the UI can show *why* a review got its label.
"""

from __future__ import annotations

import json
import math
import threading

import joblib
import numpy as np

from models.train_model import CARD_PATH, PIPELINE_PATH, cleaner_fingerprint, train
from preprocessing.text_cleaner import CleanOptions, clean_review

_lock = threading.Lock()
_pipeline = None
_card: dict | None = None

DEFAULT_OPTIONS = {"remove_stopwords": True, "keep_negations": True, "lemmatize": True}


def model_available() -> bool:
    return PIPELINE_PATH.exists() and CARD_PATH.exists()


def load_model(progress=None):
    """Load the saved pipeline (training it first if it doesn't exist yet)."""
    global _pipeline, _card
    with _lock:
        if _pipeline is None:
            stale = False
            if model_available():
                card = json.loads(CARD_PATH.read_text())
                # Retrain if the preprocessing code changed since the model was trained.
                stale = card.get("preprocessing_fingerprint") != cleaner_fingerprint()
            if not model_available() or stale:
                train(progress=progress or (lambda *_: None))
            _pipeline = joblib.load(PIPELINE_PATH)
            _card = json.loads(CARD_PATH.read_text())
        return _pipeline, _card


def reset_cache() -> None:
    global _pipeline, _card
    with _lock:
        _pipeline, _card = None, None


def _classes(pipeline) -> tuple[int, int]:
    classes = list(pipeline.named_steps["nb"].classes_)
    return classes.index("positive"), classes.index("negative")


def predict_rows(rows: list[dict], preprocessing_options: dict, progress=None) -> list[dict]:
    """
    `rows`: kept preprocessing rows (id, original, cleaned, source_label, date).
    Returns one prediction per row.
    """
    pipeline, _ = load_model(progress)
    defaults = preprocessing_options == DEFAULT_OPTIONS
    texts = [
        r["cleaned"] if defaults else " ".join(clean_review(r["original"], CleanOptions()).tokens)
        for r in rows
    ]
    if not texts:
        return []
    proba = pipeline.predict_proba(texts)
    pos_i, _neg_i = _classes(pipeline)
    out = []
    for r, text, p in zip(rows, texts, proba):
        p_pos = float(p[pos_i])
        label = "positive" if p_pos >= 0.5 else "negative"
        out.append(
            {
                "id": r["id"],
                "label": label,
                "prob_positive": round(p_pos, 4),
                "confidence": round(max(p_pos, 1 - p_pos), 4),
                "source_label": r.get("source_label"),
                "date": r.get("date"),
                "model_text": text,
            }
        )
    return out


def explain(model_text: str, limit: int = 12) -> dict:
    """Exact per-word contributions to the log-odds of positive vs negative."""
    pipeline, _ = load_model()
    tfidf = pipeline.named_steps["tfidf"]
    nb = pipeline.named_steps["nb"]
    pos_i, neg_i = _classes(pipeline)
    x = tfidf.transform([model_text])                       # 1 x V sparse TF-IDF row
    ratio = nb.feature_log_prob_[pos_i] - nb.feature_log_prob_[neg_i]
    vocab = tfidf.get_feature_names_out()

    contribs = [
        {"term": vocab[j], "weight": round(float(w), 4), "contribution": round(float(w * ratio[j]), 4)}
        for j, w in zip(x.indices.tolist(), x.data.tolist())
    ]
    prior = float(nb.class_log_prior_[pos_i] - nb.class_log_prior_[neg_i])
    log_odds = prior + sum(c["contribution"] for c in contribs)
    p_pos = 1 / (1 + math.exp(-log_odds))

    known = {t for t in model_text.split()}
    in_vocab = {c["term"] for c in contribs}
    unknown = sorted(t for t in known if t not in tfidf.vocabulary_ and t not in in_vocab)

    contribs.sort(key=lambda c: c["contribution"])
    return {
        "prior_log_odds": round(prior, 4),
        "log_odds": round(log_odds, 4),
        "prob_positive": round(p_pos, 4),
        "label": "positive" if p_pos >= 0.5 else "negative",
        "towards_positive": [c for c in reversed(contribs) if c["contribution"] > 0][:limit],
        "towards_negative": [c for c in contribs if c["contribution"] < 0][:limit],
        "features_used": len(contribs),
        # Words the model never saw in training contribute nothing.
        "unknown_words": unknown[:30],
        "unknown_count": len(unknown),
    }


def summarise(predictions: list[dict], n_bins: int = 6) -> dict:
    """
    Counts, percentages and a confidence histogram for the job's predictions.

    Naive Bayes on L2-normalised TF-IDF gives compressed probabilities (short
    reviews often land between 0.4 and 0.6), so fixed 10%-wide bins would put
    everything in one bar. The bins instead span 50% up to the highest
    confidence actually seen (rounded up to 5%), so the chart shows *relative*
    confidence. Bin edges are reported, so nothing is hidden.
    """
    n = len(predictions)
    pos = sum(1 for p in predictions if p["label"] == "positive")
    max_conf = max((p["confidence"] for p in predictions), default=0.5)
    upper = min(1.0, max(0.6, math.ceil(max_conf * 20) / 20))
    edges = np.linspace(0.5, upper, n_bins + 1)
    hist = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = k == n_bins - 1
        in_bin = [p for p in predictions if lo <= p["confidence"] < hi or (last and p["confidence"] >= hi)]
        hist.append(
            {
                "range": [round(float(lo), 4), round(float(hi), 4)],
                "positive": sum(1 for p in in_bin if p["label"] == "positive"),
                "negative": sum(1 for p in in_bin if p["label"] == "negative"),
            }
        )
    return {
        "n": n,
        "positive": pos,
        "negative": n - pos,
        "positive_pct": round(100 * pos / n, 1) if n else 0,
        "negative_pct": round(100 * (n - pos) / n, 1) if n else 0,
        "mean_confidence": round(sum(p["confidence"] for p in predictions) / n, 4) if n else 0,
        "max_confidence": round(max_conf, 4),
        "confidence_histogram": hist,
    }
