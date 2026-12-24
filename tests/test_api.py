"""Tests for the customer churn API."""

import pytest

import api


VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 59.85,
    "TotalCharges": 718.2,
}


def test_health() -> None:
    assert api.health()["status"] == "ok"


def test_root_describes_routes() -> None:
    assert api.root()["prediction"] == "POST /predict"


def test_prediction_validates_input() -> None:
    invalid = {**VALID_CUSTOMER, "SeniorCitizen": 2}
    with pytest.raises(ValueError):
        api.CustomerRequest.model_validate(invalid)


def test_prediction_returns_model_response() -> None:
    if api.model is None or api.preprocessor is None:
        pytest.skip("model artifacts are not available")
    response = api.predict(api.CustomerRequest.model_validate(VALID_CUSTOMER))
    assert response.prediction in {"Yes", "No"}
    assert 0 <= response.churn_probability <= 1


def test_batch_prediction_returns_one_result_per_customer() -> None:
    if api.model is None or api.preprocessor is None:
        pytest.skip("model artifacts are not available")
    request = api.BatchPredictionRequest(
        customers=[
            api.CustomerRequest.model_validate(VALID_CUSTOMER),
            api.CustomerRequest.model_validate(
                {**VALID_CUSTOMER, "tenure": 2, "Contract": "Month-to-month"}
            ),
        ]
    )
    response = api.predict_batch(request)
    assert len(response.predictions) == 2
    assert all(item.prediction in {"Yes", "No"} for item in response.predictions)
