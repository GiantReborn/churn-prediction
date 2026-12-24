"""Reusable preprocessing for the Telco churn dataset."""

from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from churn_prediction.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT
from churn_prediction.data.loader import load_raw_data


class ChurnPreprocessor:
    """Fit one-hot encoding on training data and transform new records."""

    def __init__(self, test_size: float = 0.3, random_state: int = 42) -> None:
        self.test_size = test_size
        self.random_state = random_state
        self.transformer: ColumnTransformer | None = None

    def _create_transformer(self, X: pd.DataFrame) -> ColumnTransformer:
        categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()
        return ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(
                        drop="first",
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                    categorical_columns,
                )
            ],
            remainder="passthrough",
        )

    def fit_transform(
        self, data: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data, fit only on train, and transform both partitions."""

        X = data.drop(columns=["Churn"])
        y = data["Churn"]
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        self.transformer = self._create_transformer(X_train_raw)
        X_train = self.transformer.fit_transform(X_train_raw)
        X_test = self.transformer.transform(X_test_raw)
        feature_names = self.transformer.get_feature_names_out()
        return (
            pd.DataFrame(X_train, columns=feature_names),
            pd.DataFrame(X_test, columns=feature_names),
            y_train.reset_index(drop=True),
            y_test.reset_index(drop=True),
        )

    def transform(self, data: pd.DataFrame):
        """Transform inference records with the fitted transformer."""

        if self.transformer is None:
            raise ValueError("Preprocessor has not been fitted")
        return self.transformer.transform(data)

    def get_feature_names_out(self):
        """Return transformed feature names for model input DataFrames."""

        if self.transformer is None:
            raise ValueError("Preprocessor has not been fitted")
        return self.transformer.get_feature_names_out()

    def save(self, path: Path | None = None) -> Path:
        """Save this fitted preprocessor."""

        if self.transformer is None:
            raise ValueError("Preprocessor has not been fitted")
        output = path or MODELS_DIR / "preprocessor.pkl"
        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, output)
        return output


def preprocess_dataset(
    raw_path: Path | None = None,
    params_path: Path | None = None,
) -> ChurnPreprocessor:
    """Run preprocessing and write the pipeline's processed artifacts."""

    params_file = params_path or PROJECT_ROOT / "params.yaml"
    with params_file.open() as file:
        params = yaml.safe_load(file)
    settings = params["preprocess"]
    preprocessor = ChurnPreprocessor(
        test_size=settings["test_size"],
        random_state=settings["random_state"],
    )
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(
        load_raw_data(raw_path)
    )
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(PROCESSED_DATA_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DATA_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED_DATA_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DATA_DIR / "y_test.csv", index=False)
    preprocessor.save()
    return preprocessor
