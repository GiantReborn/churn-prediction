"""Reusable cross-validation and hyperparameter-search helpers."""

from typing import Any

import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold


def create_search(
    estimator,
    parameter_grid: dict[str, list[Any]],
    folds: int,
    random_state: int,
    scoring: str,
    positive_label: str = "Yes",
    n_jobs: int = 1,
) -> GridSearchCV:
    """Create the project's standard stratified hyperparameter search."""

    cv = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=random_state,
    )
    scorer = make_scorer(
        __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score,
        pos_label=positive_label,
    ) if scoring == "f1" else scoring
    return GridSearchCV(
        estimator=estimator,
        param_grid=parameter_grid,
        scoring=scorer,
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )


def load_processed_training_data(root_dir) -> tuple[pd.DataFrame, pd.Series]:
    """Load the canonical processed training features and labels."""

    X_train = pd.read_csv(root_dir / "data" / "processed" / "X_train.csv")
    y_train = pd.read_csv(root_dir / "data" / "processed" / "y_train.csv").squeeze(
        "columns"
    )
    return X_train, y_train
