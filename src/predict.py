"""
This script loads the trained churn prediction model and preprocessor, and makes predictions for a new customer.
The example customer data is provided in the form of a dictionary, which is then converted to a
    DataFrame and preprocessed before making predictions.


"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from churn_prediction.config import MODEL_VARIANT, model_filename


root_dir = Path(__file__).resolve().parent.parent
preprocessor_path = root_dir / "models" / "preprocessor.pkl"
model_path = root_dir / "models" / model_filename(MODEL_VARIANT)


# Load preprocessor
preprocessor = joblib.load(preprocessor_path)
# Load model
model = joblib.load(model_path)

parser = argparse.ArgumentParser(description="Predict churn for a customer CSV.")
parser.add_argument(
    "--input",
    required=True,
    help="Path to a CSV containing one or more customer records.",
)
args = parser.parse_args()

# Read new customer
customer_data = pd.read_csv(args.input)

# Transform customer data using the preprocessor
customer_data = preprocessor.transform(customer_data)
if hasattr(preprocessor, "get_feature_names_out"):
    customer_data = pd.DataFrame(
        customer_data,
        columns=preprocessor.get_feature_names_out(),
    )

# Make prediction
prediction = model.predict(customer_data)

probabilities = model.predict_proba(customer_data)
classes = list(model.classes_)
churn_probability = probabilities[:, classes.index("Yes")]
for label, probability in zip(prediction, churn_probability):
    print(f"Prediction: {label}")
    print(f"Churn Probability: {probability:.4f}")
