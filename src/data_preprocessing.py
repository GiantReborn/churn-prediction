"""DVC entry point for the reusable preprocessing pipeline."""

from churn_prediction.data.preprocessor import preprocess_dataset


if __name__ == "__main__":
    preprocess_dataset()
    print("Preprocessing complete.")
