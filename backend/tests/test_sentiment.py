"""Sentiment model tests: metrics, prediction, explanations (toy model) and the real model card."""

import math

import numpy as np
import pytest

from evaluation.metrics import classification_metrics
from models import predict
from models.predict import DEFAULT_OPTIONS, explain, predict_rows, summarise


# --- metrics -----------------------------------------------------------------------------

def test_metrics_match_hand_calculation():
    y_true = ["positive"] * 6 + ["negative"] * 4
    y_pred = ["positive"] * 5 + ["negative"] + ["positive"] * 2 + ["negative"] * 2
    m = classification_metrics(y_true, y_pred)
    # TP=5, FN=1, FP=2, TN=2  (positive as the class of interest)
    assert m["confusion_matrix"]["matrix"] == [[5, 1], [2, 2]]
    assert m["accuracy"] == 0.7
    assert m["per_class"]["positive"]["precision"] == round(5 / 7, 4)
    assert m["per_class"]["positive"]["recall"] == round(5 / 6, 4)
    p, r = 5 / 7, 5 / 6
    assert m["per_class"]["positive"]["f1"] == round(2 * p * r / (p + r), 4)
    assert m["per_class"]["negative"]["recall"] == 0.5
    assert m["majority_baseline"] == 0.6


def test_metrics_empty():
    assert classification_metrics([], []) == {"n": 0}


# --- prediction ------------------------------------------------------------------------------

def rows(*texts, labels=None):
    labels = labels or [None] * len(texts)
    return [
        {"id": f"r{i}", "original": t, "cleaned": t, "source_label": l, "date": None}
        for i, (t, l) in enumerate(zip(texts, labels))
    ]


def test_predictions_and_probabilities():
    preds = predict_rows(rows("great fun excellent", "boring crash waste"), DEFAULT_OPTIONS)
    assert [p["label"] for p in preds] == ["positive", "negative"]
    for p in preds:
        assert 0 <= p["prob_positive"] <= 1
        assert p["confidence"] == round(max(p["prob_positive"], 1 - p["prob_positive"]), 4)


def test_site_labels_are_never_used_as_predictions():
    # The site says "positive", but the text is clearly negative: the model must disagree.
    preds = predict_rows(rows("boring crash waste bad", labels=["positive"]), DEFAULT_OPTIONS)
    assert preds[0]["label"] == "negative" and preds[0]["source_label"] == "positive"


def test_non_default_preprocessing_is_recleaned_for_the_model():
    r = rows("unused")
    r[0]["original"] = "It is not great, it's BORING!!!"
    r[0]["cleaned"] = "it is not great it is boring"       # e.g. stopwords kept by the user
    pred = predict_rows(r, {**DEFAULT_OPTIONS, "remove_stopwords": False})[0]
    assert pred["model_text"] == "not great boring"           # default cleaning, as in training


def test_explanation_reproduces_the_models_log_odds(toy_model):
    text = "great boring fun crash unseenword"
    e = explain(text)
    lp = toy_model.predict_log_proba([text])[0]
    classes = list(toy_model.classes_)
    expected = lp[classes.index("positive")] - lp[classes.index("negative")]
    assert e["log_odds"] == pytest.approx(expected, abs=1e-3)
    assert e["prob_positive"] == pytest.approx(1 / (1 + math.exp(-expected)), abs=1e-3)
    assert e["prior_log_odds"] == pytest.approx(0.0, abs=1e-9)           # toy data is balanced
    assert {c["term"] for c in e["towards_positive"]} >= {"great", "fun"}
    assert {c["term"] for c in e["towards_negative"]} >= {"boring", "crash"}
    assert e["unknown_words"] == ["unseenword"]


def test_summary_counts_and_histogram():
    preds = predict_rows(rows("great fun", "excellent love", "boring crash", "great"), DEFAULT_OPTIONS)
    s = summarise(preds)
    assert s["n"] == 4 and s["positive"] + s["negative"] == 4
    assert s["positive_pct"] + s["negative_pct"] == pytest.approx(100)
    assert sum(b["positive"] + b["negative"] for b in s["confidence_histogram"]) == 4


# --- the real model -------------------------------------------------------------------------

@pytest.mark.real_model
def test_real_model_card_is_sound():
    if not predict.model_available():
        pytest.skip("Run `python -m models.train_model` first")
    predict.reset_cache()
    _, card = predict.load_model()
    assert card["split"] == {**card["split"], "train": 1600, "test": 400, "stratified": True}
    assert card["test_metrics"]["n"] == 400
    assert card["test_metrics"]["accuracy"] >= 0.75                 # NB on this corpus: ~0.80-0.85
    assert card["test_metrics"]["accuracy"] > card["test_metrics"]["majority_baseline"]
    assert card["hyperparameters"]["alpha"] in card["hyperparameters"]["searched"]["alpha"]
    pos = {w["term"] for w in card["informative_words"]["positive"]}
    neg = {w["term"] for w in card["informative_words"]["negative"]}
    assert not pos & neg
    assert {"bad", "waste", "boring"} & neg
    predict.reset_cache()
