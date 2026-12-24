"""Central project paths and environment-backed runtime settings."""

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

class Settings(BaseSettings):
    """Runtime settings shared by training, evaluation, and serving."""

    model_config = SettingsConfigDict(extra="ignore")

    model_variant: str = "decision_tree"
    model_version: str = "local"
    mlflow_tracking_uri: str = f"sqlite:///{PROJECT_ROOT / 'mlruns.db'}"
    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
MODEL_VARIANT = settings.model_variant
MODEL_VERSION = settings.model_version
MLFLOW_TRACKING_URI = settings.mlflow_tracking_uri


def resolve_serving_variant(requested: str | None = None) -> str:
    """Resolve an API model request, defaulting to the promoted champion."""

    requested = requested or os.getenv("API_MODEL_VARIANT") or os.getenv(
        "MODEL_VARIANT", "champion"
    )
    if requested != "champion":
        return requested
    manifest_path = MODELS_DIR / "champion.json"
    if not manifest_path.exists():
        return "decision_tree"
    import json

    return json.loads(manifest_path.read_text())["champion"]


def model_filename(variant: str = MODEL_VARIANT) -> str:
    """Return the artifact filename for a supported model variant."""

    if variant == "decision_tree":
        return "churn_model.pkl"
    if variant == "random_forest":
        return "random_forest_model.pkl"
    raise ValueError("variant must be 'decision_tree' or 'random_forest'")
