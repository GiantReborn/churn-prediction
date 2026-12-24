"""Lightweight prediction logging and monitoring summaries."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from churn_prediction.config import REPORTS_DIR


def prediction_log_path() -> Path:
    """Return the configured append-only prediction log path."""

    return Path(os.getenv("PREDICTION_LOG_PATH", REPORTS_DIR / "predictions.jsonl"))


def log_prediction(
    *, prediction: str, churn_probability: float, model_variant: str, model_version: str
) -> None:
    """Record one prediction without allowing logging to break inference."""

    path = prediction_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "prediction": prediction,
            "churn_probability": churn_probability,
            "model_variant": model_variant,
            "model_version": model_version,
        }
        with path.open("a") as file:
            file.write(json.dumps(record) + "\n")
    except OSError:
        return


def summarize_predictions(path: Path | None = None) -> dict[str, float | int]:
    """Summarize observed predictions for basic operational monitoring."""

    path = path or prediction_log_path()
    if not path.exists():
        return {
            "prediction_count": 0,
            "predicted_churn_rate": 0.0,
            "mean_churn_probability": 0.0,
        }
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    if not records:
        return {
            "prediction_count": 0,
            "predicted_churn_rate": 0.0,
            "mean_churn_probability": 0.0,
        }
    probabilities = [float(record["churn_probability"]) for record in records]
    churn_count = sum(record["prediction"] == "Yes" for record in records)
    return {
        "prediction_count": len(records),
        "predicted_churn_rate": churn_count / len(records),
        "mean_churn_probability": sum(probabilities) / len(probabilities),
    }
