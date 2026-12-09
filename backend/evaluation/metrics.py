"""
Classification metrics.

For a binary sentiment task with "positive" as the class of interest:

                      predicted positive   predicted negative
    actual positive         TP                   FN
    actual negative         FP                   TN

    accuracy  = (TP + TN) / all            how often the model is right overall
    precision = TP / (TP + FP)             of reviews called positive, how many were
    recall    = TP / (TP + FN)             of truly positive reviews, how many were found
    F1        = 2PR / (P + R)              harmonic mean: high only if both are high

Metrics are reported per class (each class in turn treated as "positive") and
as a macro average (the plain mean of the two), so an imbalanced set, such as
Steam games where 90% of reviews are positive, can't hide a weak minority class
behind a high accuracy.
"""

from __future__ import annotations

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

LABELS = ["positive", "negative"]


def classification_metrics(y_true: list[str], y_pred: list[str], labels: list[str] = LABELS) -> dict:
    if not y_true:
        return {"n": 0}
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = {
        label: {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "per_class": per_class,
        "macro": {
            "precision": round(float(precision.mean()), 4),
            "recall": round(float(recall.mean()), 4),
            "f1": round(float(f1.mean()), 4),
        },
        # rows = actual, columns = predicted, both in `labels` order
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
        # the majority-class baseline: what you'd get by always guessing the commoner label
        "majority_baseline": round(max(y_true.count(l) for l in labels) / len(y_true), 4),
    }
