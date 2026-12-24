"""FastAPI service for customer-churn predictions."""

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from churn_prediction.config import (
    MODEL_VERSION,
    model_filename,
    resolve_serving_variant,
)
from churn_prediction.monitoring import log_prediction


ROOT_DIR = Path(__file__).resolve().parent.parent
REQUESTED_MODEL_VARIANT = os.getenv("API_MODEL_VARIANT") or os.getenv(
    "MODEL_VARIANT", "champion"
)
MODEL_VARIANT = resolve_serving_variant(REQUESTED_MODEL_VARIANT)
if MODEL_VARIANT not in {"decision_tree", "random_forest"}:
    raise ValueError(
        "MODEL_VARIANT must be either 'decision_tree' or 'random_forest'"
    )
MODEL_FILENAME = model_filename(MODEL_VARIANT)
MODEL_PATH = ROOT_DIR / "models" / MODEL_FILENAME
PREPROCESSOR_PATH = ROOT_DIR / "models" / "preprocessor.pkl"


class CustomerRequest(BaseModel):
    """Features expected by the trained Telco churn model."""

    model_config = ConfigDict(extra="forbid")

    customerID: str | None = None
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class PredictionResponse(BaseModel):
    prediction: str
    churn_probability: float = Field(ge=0, le=1)
    model_variant: str
    model_version: str


class BatchPredictionRequest(BaseModel):
    """A bounded collection of customers for batch prediction."""

    customers: list[CustomerRequest] = Field(min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    """Predictions returned for a batch request, in input order."""

    predictions: list[PredictionResponse]


app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0",
    description="Predicts whether a Telco customer is likely to churn.",
)

try:
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)
    LOAD_ERROR = None
except Exception as exc:  # Keep /health available so deployment reports the error.
    preprocessor = None
    model = None
    LOAD_ERROR = str(exc)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness endpoint; the process is running if this returns 200."""

    return {"status": "ok", "service": "customer-churn-api"}


@app.get("/")
def root() -> dict[str, str]:
    """Small landing response for users opening the base URL."""

    return {
        "service": "customer-churn-api",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "readiness": "/ready",
        "prediction": "POST /predict",
        "batch_prediction": "POST /predict/batch",
    }


@app.get("/ready")
def readiness() -> dict[str, str]:
    """Readiness endpoint; only returns 200 when model artifacts loaded."""

    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifacts are unavailable: {LOAD_ERROR}",
        )
    return {
        "status": "ready",
        "model_variant": MODEL_VARIANT,
        "model_version": MODEL_VERSION,
    }


@app.get("/model-info")
def model_info() -> dict[str, str]:
    """Report which model variant and version the API is serving."""

    return {
        "requested_variant": REQUESTED_MODEL_VARIANT,
        "serving_variant": MODEL_VARIANT,
        "model_file": MODEL_FILENAME,
        "model_version": MODEL_VERSION,
    }


def _predict_customer(customer: CustomerRequest) -> PredictionResponse:
    """Generate one prediction using the loaded serving artifacts."""

    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifacts are unavailable: {LOAD_ERROR}",
        )

    features = customer.model_dump(exclude={"customerID"})
    customer_frame = pd.DataFrame([features])

    try:
        transformed = preprocessor.transform(customer_frame)
        if hasattr(preprocessor, "get_feature_names_out"):
            transformed = pd.DataFrame(
                transformed,
                columns=preprocessor.get_feature_names_out(),
            )
        prediction = str(model.predict(transformed)[0])
        probabilities = model.predict_proba(transformed)[0]
        classes = list(model.classes_)
        churn_probability = float(probabilities[classes.index("Yes")])
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unable to generate prediction: {exc}",
        ) from exc

    log_prediction(
        prediction=prediction,
        churn_probability=churn_probability,
        model_variant=MODEL_VARIANT,
        model_version=MODEL_VERSION,
    )
    return PredictionResponse(
        prediction=prediction,
        churn_probability=churn_probability,
        model_variant=MODEL_VARIANT,
        model_version=MODEL_VERSION,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerRequest) -> PredictionResponse:
    """Return a churn prediction for one customer."""

    return _predict_customer(customer)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Return predictions for multiple customers in input order."""

    return BatchPredictionResponse(
        predictions=[_predict_customer(customer) for customer in request.customers]
    )
