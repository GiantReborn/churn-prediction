"""Compare trained model reports and produce a champion manifest."""

import json
from pathlib import Path

import mlflow
import pandas as pd

from churn_prediction.config import MLFLOW_TRACKING_URI, MODELS_DIR, REPORTS_DIR


def compare_and_promote() -> dict:
    """Select the highest-F1 model and write a deployment manifest."""

    report_paths = {
        "decision_tree": REPORTS_DIR / "metrics.json",
        "random_forest": REPORTS_DIR / "random_forest" / "metrics.json",
    }
    rows = []
    for variant, path in report_paths.items():
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        metrics = payload.get("metrics", payload)
        rows.append({
            "model_variant": variant,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
        })
    if not rows:
        raise FileNotFoundError("No model evaluation reports are available")

    comparison = pd.DataFrame(rows).sort_values("f1_score", ascending=False)
    champion = comparison.iloc[0].to_dict()
    manifest = {
        "champion": champion["model_variant"],
        "model_path": (
            "models/random_forest_model.pkl"
            if champion["model_variant"] == "random_forest"
            else "models/churn_model.pkl"
        ),
        "selection_metric": "f1_score",
        "selection_score": champion["f1_score"],
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    (MODELS_DIR / "champion.json").write_text(json.dumps(manifest, indent=2))

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("customer-churn-model-selection")
    with mlflow.start_run(run_name="select-champion"):
        mlflow.log_param("champion", manifest["champion"])
        mlflow.log_param("selection_metric", manifest["selection_metric"])
        for row in rows:
            prefix = row["model_variant"]
            mlflow.log_metrics({f"{prefix}_{key}": value for key, value in row.items() if key != "model_variant"})
        mlflow.log_artifact(str(REPORTS_DIR / "model_comparison.csv"))
        mlflow.log_dict(manifest, "champion.json")

    return manifest
