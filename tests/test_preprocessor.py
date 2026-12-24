"""Tests for reusable preprocessing."""

import pandas as pd

from churn_prediction.data.preprocessor import ChurnPreprocessor


def test_preprocessor_fits_and_preserves_feature_names() -> None:
    data = pd.DataFrame(
        [
            {"Churn": "No", "gender": "Female", "tenure": 1, "MonthlyCharges": 10.0},
            {"Churn": "Yes", "gender": "Male", "tenure": 12, "MonthlyCharges": 80.0},
            {"Churn": "No", "gender": "Female", "tenure": 24, "MonthlyCharges": 50.0},
            {"Churn": "Yes", "gender": "Male", "tenure": 3, "MonthlyCharges": 90.0},
        ]
    )
    preprocessor = ChurnPreprocessor(test_size=0.5, random_state=42)
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(data)

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(preprocessor.get_feature_names_out()) == X_train.shape[1]
