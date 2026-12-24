"""Tests for shared evaluation metrics."""

from churn_prediction.evaluation.metrics import evaluate_predictions


def test_evaluation_metrics_are_consistent() -> None:
    metrics = evaluate_predictions(["No", "Yes", "Yes"], ["No", "Yes", "No"])
    assert set(metrics) == {"accuracy", "precision", "recall", "f1_score"}
    assert metrics["accuracy"] == 2 / 3
