"""Tests for model construction."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from churn_prediction.models.factory import create_model


def test_create_decision_tree() -> None:
    model = create_model(
        "decision_tree", {"random_state": 42, "class_weight": "balanced"}
    )
    assert isinstance(model, DecisionTreeClassifier)


def test_create_random_forest() -> None:
    model = create_model(
        "random_forest",
        {"random_state": 42, "class_weight": "balanced", "n_jobs": 1},
    )
    assert isinstance(model, RandomForestClassifier)
