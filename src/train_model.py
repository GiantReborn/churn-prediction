import tempfile
from pathlib import Path

import joblib
import mlflow
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import yaml
from matplotlib import pyplot as plt
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import learning_curve

from churn_prediction.config import MLFLOW_TRACKING_URI, MODEL_VARIANT
from churn_prediction.models.trainer import create_search, load_processed_training_data
from churn_prediction.models.factory import create_model, model_label

path_dir = Path(__file__).resolve().parent.parent
model_dir = path_dir / "models"
model_dir.mkdir(parents=True, exist_ok=True)
root_dir = path_dir
variant = MODEL_VARIANT
is_random_forest = variant == "random_forest"
variant_config = "random_forest" if is_random_forest else "model"
model_name = model_label(variant)
experiment_name = (
    "customer-churn-random-forest"
    if is_random_forest
    else "customer-churn-decision-tree"
)
run_name = (
    "grid-search-random-forest"
    if is_random_forest
    else "grid-search-decision-tree"
)
reports_dir = root_dir / "reports" / variant if is_random_forest else root_dir / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)
model_filename = "random_forest_model.pkl" if is_random_forest else "churn_model.pkl"


def save_search_visualizations(cv_results, output_dir, label):
    """Create visual summaries of the hyperparameter search."""

    results = pd.DataFrame(cv_results).reset_index(drop=True)
    iterations = np.arange(1, len(results) + 1)

    search_plot = output_dir / "grid_search_progress.png"
    fig, score_axis = plt.subplots(figsize=(11, 6))
    score_axis.plot(
        iterations,
        results["mean_test_score"],
        marker="o",
        color="#2f80ed",
        label="Mean CV F1",
    )
    score_axis.fill_between(
        iterations,
        results["mean_test_score"] - results["std_test_score"],
        results["mean_test_score"] + results["std_test_score"],
        color="#2f80ed",
        alpha=0.15,
        label="CV standard deviation",
    )
    best_index = int(results["mean_test_score"].idxmax())
    score_axis.scatter(
        [best_index + 1],
        [results.loc[best_index, "mean_test_score"]],
        color="#27ae60",
        marker="*",
        s=180,
        zorder=3,
        label="Best candidate",
    )
    score_axis.set_title(f"{label} hyperparameter search progress")
    score_axis.set_xlabel("Candidate evaluated by GridSearchCV")
    score_axis.set_ylabel("Mean cross-validation F1")
    score_axis.set_ylim(0, 1)
    score_axis.set_xticks(iterations)
    score_axis.grid(True, axis="both", linestyle="--", alpha=0.35)
    score_axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(search_plot, dpi=300)
    plt.close(fig)

    tree_plot = None
    if "param_n_estimators" in results:
        tree_results = results.dropna(subset=["param_n_estimators"]).copy()
        tree_results["n_estimators"] = tree_results["param_n_estimators"].astype(int)
        tree_results = (
            tree_results.groupby("n_estimators", as_index=False)
            .agg(
                mean_cv_f1=("mean_test_score", "mean"),
                std_cv_f1=("std_test_score", "mean"),
            )
            .sort_values("n_estimators")
        )
        tree_plot = output_dir / "n_estimators_cv_progress.png"
        fig, axis = plt.subplots(figsize=(9, 6))
        axis.errorbar(
            tree_results["n_estimators"],
            tree_results["mean_cv_f1"],
            yerr=tree_results["std_cv_f1"],
            marker="o",
            capsize=4,
            color="#9b51e0",
        )
        axis.set_title("Random Forest cross-validation by number of trees")
        axis.set_xlabel("Number of trees (n_estimators)")
        axis.set_ylabel("Mean cross-validation F1")
        axis.set_ylim(0, 1)
        axis.set_xticks(tree_results["n_estimators"])
        axis.grid(True, axis="both", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(tree_plot, dpi=300)
        plt.close(fig)

    return search_plot, tree_plot

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(experiment_name)
mlflow.set_system_metrics_sampling_interval(1)

with open(root_dir / "params.yaml") as file:
    params = yaml.safe_load(file)

# Load training data
X_train, y_train = load_processed_training_data(path_dir)


model_params = params[variant_config]
search_params = model_params if is_random_forest else params["cv"]
model = create_model(variant, model_params)

scoring = make_scorer(f1_score, pos_label="Yes")

search = create_search(
    estimator=model,
    parameter_grid=search_params["parameter_grid"],
    folds=search_params.get("folds", params["cv"]["folds"]),
    random_state=params["split"]["random_state"],
    scoring=search_params.get("scoring", params["cv"]["scoring"]),
    n_jobs=search_params.get(
        "search_n_jobs", search_params.get("n_jobs", params["cv"].get("n_jobs", 1))
    ),
)

cv = search.cv

with mlflow.start_run(
    run_name=run_name,
    log_system_metrics=True,
) as run:
    mlflow.log_params(
        {
            "algorithm": model_params["algorithm"],
            "cv_folds": search_params.get("folds", params["cv"]["folds"]),
            "scoring": search_params.get("scoring", params["cv"]["scoring"]),
            "random_state": model_params["random_state"],
            "class_weight": model_params["class_weight"],
            "n_jobs": model_params.get("n_jobs", model_params.get("search_n_jobs", 1)),
        }
    )

    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    search_plot, tree_plot = save_search_visualizations(
        search.cv_results_, reports_dir, model_name
    )
    mlflow.log_artifact(str(search_plot), artifact_path="reports")
    if tree_plot is not None:
        mlflow.log_artifact(str(tree_plot), artifact_path="reports")

    mlflow.log_params(
        {f"best_{key}": value for key, value in search.best_params_.items()}
    )
    mlflow.log_metric("cv_f1", search.best_score_)

    # GridSearchCV is not epoch-based, so expose each hyperparameter candidate
    # as a step and as a nested run for comparison in the MLflow UI.
    for iteration, (candidate, score, score_std, fit_time) in enumerate(
        zip(
            search.cv_results_["params"],
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
            search.cv_results_["mean_fit_time"],
        ),
        start=1,
    ):
        mlflow.log_metric("grid_cv_f1", float(score), step=iteration)
        with mlflow.start_run(
            run_name=f"candidate-{iteration:02d}",
            nested=True,
            log_system_metrics=False,
        ):
            mlflow.log_params({key: value for key, value in candidate.items()})
            mlflow.log_param("iteration", iteration)
            mlflow.log_metric("cv_f1", float(score))
            mlflow.log_metric("cv_f1_std", float(score_std))
            mlflow.log_metric("mean_fit_time_seconds", float(fit_time))

    # Tree ensembles do not train through epochs. This learning curve shows how
    # train and validation F1 change as more training data is used.
    train_sizes, train_scores, validation_scores = learning_curve(
        best_model,
        X_train,
        y_train,
        cv=cv,
        train_sizes=np.linspace(0.2, 1.0, 5),
        scoring=scoring,
        n_jobs=search_params.get(
            "search_n_jobs", search_params.get("n_jobs", params["cv"].get("n_jobs", 1))
        ),
    )
    train_mean = train_scores.mean(axis=1)
    validation_mean = validation_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    validation_std = validation_scores.std(axis=1)

    for iteration, (train_size, train_score, validation_score) in enumerate(
        zip(train_sizes, train_mean, validation_mean),
        start=1,
    ):
        mlflow.log_metric("learning_train_f1", float(train_score), step=iteration)
        mlflow.log_metric(
            "learning_validation_f1", float(validation_score), step=iteration
        )
        mlflow.log_metric("learning_train_samples", float(train_size), step=iteration)

    progress_plot = reports_dir / "training_progress.png"
    progress_data = reports_dir / "training_progress.csv"
    pd.DataFrame(
        {
            "train_size": train_sizes,
            "train_f1": train_mean,
            "train_f1_std": train_std,
            "validation_f1": validation_mean,
            "validation_f1_std": validation_std,
        }
    ).to_csv(progress_data, index=False)
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, marker="o", label="Training F1")
    plt.plot(train_sizes, validation_mean, marker="o", label="Validation F1")
    plt.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15,
    )
    plt.fill_between(
        train_sizes,
        validation_mean - validation_std,
        validation_mean + validation_std,
        alpha=0.15,
    )
    plt.title(f"{model_name} learning curve")
    plt.xlabel("Number of training samples")
    plt.ylabel("F1 score")
    plt.xticks(train_sizes.astype(int))
    plt.ylim(0, 1)
    plt.grid(True, which="major", axis="both", linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(progress_plot, dpi=300)
    plt.close()
    mlflow.log_artifact(str(progress_plot), artifact_path="reports")
    mlflow.log_artifact(str(progress_data), artifact_path="reports")

    with tempfile.TemporaryDirectory() as temp_dir:
        cv_results_path = Path(temp_dir) / "grid_search_results.csv"
        pd.DataFrame(search.cv_results_).to_csv(cv_results_path, index=False)
        mlflow.log_artifact(str(cv_results_path), artifact_path="search")

    model_path = model_dir / model_filename
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(str(model_path), artifact_path="model")

    (reports_dir / "mlflow_run_id.txt").write_text(run.info.run_id)

    print("MLflow run:", run.info.run_id)
    print("Best parameters:", search.best_params_)
    print("Best CV F1:", round(search.best_score_, 4))
    print("Model saved successfully.")
