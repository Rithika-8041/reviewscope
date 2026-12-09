"""
Shared fixtures.

`toy_model` swaps the real sentiment model (trained on NLTK Movie Reviews, ~1
minute) for a tiny pipeline trained on a handful of sentences, so tests are
fast and don't need the saved artifacts. It is applied automatically to every
test except those marked `real_model`.
"""

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from models import predict

TOY_TRAIN = [
    ("great fun love excellent", "positive"),
    ("excellent beautiful fun great", "positive"),
    ("love great story", "positive"),
    ("bad boring waste crash", "negative"),
    ("awful bug crash boring", "negative"),
    ("waste money bad", "negative"),
    ("not buy bug", "negative"),
    ("fun excellent", "positive"),
]

TOY_CARD = {
    "model": "TF-IDF + Multinomial Naive Bayes (toy test model)",
    "trained_at": "2026-01-01T00:00:00+00:00",
    "sklearn_version": "test",
    "dataset": {"name": "toy sentences", "size": len(TOY_TRAIN), "class_counts": {}, "domain": "test"},
    "split": {"train": 8, "test": 0, "test_size": 0, "stratified": False, "random_state": 0},
    "hyperparameters": {"alpha": 1.0, "ngram_range": [1, 1], "min_df": 1, "searched": {}},
    "cross_validation": {"folds": 0, "scoring": "none", "best_score": 0},
    "vocabulary_size": 0,
    "test_metrics": {
        "n": 2, "accuracy": 1.0,
        "per_class": {l: {"precision": 1, "recall": 1, "f1": 1, "support": 1} for l in ("positive", "negative")},
        "macro": {"precision": 1, "recall": 1, "f1": 1},
        "confusion_matrix": {"labels": ["positive", "negative"], "matrix": [[1, 0], [0, 1]]},
        "majority_baseline": 0.5,
    },
    "informative_words": {"positive": [], "negative": []},
    "training_seconds": 0,
}


def build_toy_pipeline():
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(tokenizer=str.split, preprocessor=None, lowercase=False, token_pattern=None)),
            ("nb", MultinomialNB(alpha=1.0)),
        ]
    )
    pipe.fit([t for t, _ in TOY_TRAIN], [l for _, l in TOY_TRAIN])
    return pipe


def pytest_configure(config):
    config.addinivalue_line("markers", "real_model: uses the real trained model artifacts")


@pytest.fixture(autouse=True)
def toy_model(request, monkeypatch):
    if "real_model" in request.keywords:
        yield None
        return
    pipe = build_toy_pipeline()
    monkeypatch.setattr(predict, "_pipeline", pipe)
    monkeypatch.setattr(predict, "_card", TOY_CARD)
    yield pipe
