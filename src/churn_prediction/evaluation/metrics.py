"""Reusable churn evaluation metrics."""

from typing import Any

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_predictions(
    y_true,
    predictions,
    positive_label: str = "Yes",
) -> dict[str, float]:
    """Calculate consistent classification metrics for a model variant."""

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, pos_label=positive_label)
        ),
        "recall": float(recall_score(y_true, predictions, pos_label=positive_label)),
        "f1_score": float(f1_score(y_true, predictions, pos_label=positive_label)),
    }
