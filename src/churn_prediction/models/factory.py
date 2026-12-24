"""Factory for supported churn model estimators."""

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def create_model(variant: str, config: dict[str, Any]):
    """Create an unfitted estimator for a supported model variant."""

    if variant == "decision_tree":
        return DecisionTreeClassifier(
            random_state=config["random_state"],
            class_weight=config["class_weight"],
        )
    if variant == "random_forest":
        return RandomForestClassifier(
            random_state=config["random_state"],
            class_weight=config["class_weight"],
            n_jobs=config.get("n_jobs", 1),
        )
    raise ValueError(f"Unsupported model variant: {variant}")


def model_label(variant: str) -> str:
    """Return a human-readable model name."""

    labels = {
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
    }
    try:
        return labels[variant]
    except KeyError as exc:
        raise ValueError(f"Unsupported model variant: {variant}") from exc
