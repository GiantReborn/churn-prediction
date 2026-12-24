"""
This script evaluates the performance of the trained churn prediction model on the test dataset.
It loads the test data, makes predictions using the trained model, and prints a classification report that
includes precision, recall, f1-score, and support for each class.

"""

import json
import pandas as pd
import joblib
import numpy as np
import mlflow
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
from pathlib import Path

from churn_prediction.config import MLFLOW_TRACKING_URI, MODEL_VARIANT
from churn_prediction.evaluation.metrics import evaluate_predictions


root_dir = Path(__file__).resolve().parent.parent
variant = MODEL_VARIANT
is_random_forest = variant == "random_forest"
data_dir = root_dir / "data"
processed_dir = data_dir / "processed"
model_dir = root_dir / "models"
report_dir = root_dir / "reports" / variant if is_random_forest else root_dir / "reports"
report_dir.mkdir(parents=True, exist_ok=True)
model_filename = "random_forest_model.pkl" if is_random_forest else "churn_model.pkl"
structure_filename = "random_forest_tree.png" if is_random_forest else "decision_tree.png"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

X_test = pd.read_csv(processed_dir / "X_test.csv")
y_test = pd.read_csv(processed_dir / "y_test.csv").squeeze("columns")

model = joblib.load(model_dir / model_filename)

predictions = model.predict(X_test)


def original_feature_name(feature_name):
    """Map transformed feature names back to their source columns."""
    feature_name = feature_name.replace("cat__", "").replace("remainder__", "")

    # One-hot encoded names contain the source column followed by its category.
    categorical_columns = {
        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod",
    }
    for column in categorical_columns:
        if feature_name == column or feature_name.startswith(f"{column}_"):
            return column
    return feature_name


feature_groups = {}
for column in X_test.columns:
    feature_groups.setdefault(original_feature_name(column), []).append(column)


def grouped_permutation_importance(model, X, y, groups, repeats=10):
    """Measure performance loss after shuffling each original feature group."""
    rng = np.random.RandomState(42)
    baseline = f1_score(y, model.predict(X), pos_label="Yes")
    rows = []

    for feature, columns in groups.items():
        scores = []
        for _ in range(repeats):
            shuffled = X.copy()
            row_order = rng.permutation(len(X))
            shuffled.loc[:, columns] = X.iloc[row_order][columns].to_numpy()
            score = f1_score(y, model.predict(shuffled), pos_label="Yes")
            scores.append(baseline - score)
        rows.append({
            "feature": feature,
            "importance_mean": np.mean(scores),
            "importance_std": np.std(scores),
        })

    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False)

raw_metrics = evaluate_predictions(y_test, predictions)
metrics = {key: round(value, 2) for key, value in raw_metrics.items()}
test_f1 = raw_metrics["f1_score"]


# Aggregate tree impurity importance by original feature instead of individual
# one-hot encoded columns.
tree_importance = pd.DataFrame({
    "feature": X_test.columns,
    "importance": model.feature_importances_,
})
tree_importance["original_feature"] = tree_importance["feature"].apply(
    original_feature_name
)
tree_importance = (
    tree_importance.groupby("original_feature")["importance"]
    .sum()
    .sort_values(ascending=False)
    .head(15)
    .sort_values()
)

plt.figure(figsize=(10, 7))
tree_importance.plot(kind="barh", color="#2f80ed")
plt.title("Decision-tree feature importance")
plt.xlabel("Aggregated impurity importance")
plt.ylabel("Original feature")
plt.grid(True, axis="x", linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig(report_dir / "feature_importance.png", dpi=300)
plt.close()


permutation_importance = grouped_permutation_importance(
    model, X_test, y_test, feature_groups
).head(15).sort_values("importance_mean")

plt.figure(figsize=(10, 7))
plt.barh(
    permutation_importance["feature"],
    permutation_importance["importance_mean"],
    xerr=permutation_importance["importance_std"],
    color="#27ae60",
)
plt.title("Grouped permutation importance")
plt.xlabel("Decrease in churn F1 after shuffling")
plt.ylabel("Original feature")
plt.grid(True, axis="x", linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig(report_dir / "permutation_importance.png", dpi=300)
plt.close()



plt.figure(figsize=(20, 10))

plot_model = model.estimators_[0] if is_random_forest else model
plot_title = (
    "First tree in random forest"
    if is_random_forest
    else "Decision-tree structure"
)

plot_tree(
    plot_model,
    feature_names=X_test.columns,
    class_names=["No", "Yes"],
    filled=True,
    rounded=True,
    fontsize=8
)
plt.title(plot_title)



plt.savefig(report_dir / structure_filename, dpi=300, bbox_inches="tight")
plt.close()

with open(report_dir / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

run_id_path = report_dir / "mlflow_run_id.txt"
if run_id_path.exists():
    run_id = run_id_path.read_text().strip()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)
        progress_data = report_dir / "training_progress.csv"
        if progress_data.exists():
            progress = pd.read_csv(progress_data)
            test_step = int(progress["train_size"].max())
            mlflow.log_metric("learning_test_f1", test_f1, step=test_step)

            combined_plot = report_dir / "training_validation_test.png"
            plt.figure(figsize=(10, 6))
            plt.plot(
                progress["train_size"],
                progress["train_f1"],
                marker="o",
                label="Training F1",
            )
            plt.plot(
                progress["train_size"],
                progress["validation_f1"],
                marker="o",
                label="Validation F1",
            )
            plt.scatter(
                [test_step],
                [test_f1],
                marker="X",
                s=100,
                label="Test F1",
                zorder=3,
            )
            plt.title("Training, validation, and test F1")
            plt.xlabel("Number of training samples")
            plt.ylabel("F1 score")
            plt.xticks(progress["train_size"].astype(int))
            plt.ylim(0, 1)
            plt.grid(True, which="major", axis="both", linestyle="--", alpha=0.35)
            plt.legend()
            plt.tight_layout()
            plt.savefig(combined_plot, dpi=300)
            plt.close()
            mlflow.log_artifact(str(combined_plot), artifact_path="reports")

        mlflow.log_artifact(str(report_dir / "metrics.json"), artifact_path="reports")
        for filename in (
            structure_filename,
            "feature_importance.png",
            "permutation_importance.png",
            "training_progress.csv",
            "training_validation_test.png",
        ):
            artifact = report_dir / filename
            if artifact.exists():
                mlflow.log_artifact(str(artifact), artifact_path="reports")
    print("MLflow run:", run_id)
else:
    print("MLflow run ID not found; metrics were not logged.")

print(classification_report(y_test, predictions))
