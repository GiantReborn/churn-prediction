# Churn_Predict

## Customer Churn Prediction

## Project Overview

This project compares a Decision Tree baseline with a Random Forest challenger to predict customer churn based on customer demographic, account, and service-related information from a telecommunications company.

The goal is to identify customers who are likely to leave the service (churn) so that proactive retention strategies can be implemented.

---

## Dataset

Dataset: Telco Customer Churn Dataset

Features include:

* Customer demographics
* Contract information
* Internet services
* Billing information
* Monthly and total charges

Target Variable:

* Churn (Yes / No)

---

## Project Workflow

### 1. Data Exploration (EDA)

Performed exploratory data analysis to understand customer behavior and identify potential churn indicators.

Visualizations created:

* Tenure vs Churn
* Monthly Charges vs Churn
* Total Charges vs Churn
* Contract Type vs Churn
* Churn Distribution
* Correlation Heatmap

### 2. Data Preprocessing

Steps performed:

* Converted TotalCharges to numeric values
* Removed missing values
* Dropped customerID column
* Applied One-Hot Encoding using `pd.get_dummies()`
* Split data into training and testing sets

### 3. Model Training

Algorithms used:

* Decision Tree Classifier
* Random Forest Classifier

Decision Tree parameters:

* max_depth = 6
* random_state = 42
* class_weight = balanced

The Random Forest uses its own parameter grid, including `n_estimators`, `max_depth`, `max_features`, `min_samples_split`, and `min_samples_leaf`.

### 4. Model Evaluation

Evaluation metrics used:

* Accuracy
* Precision
* Recall
* F1 Score
* Classification Report
* Confusion Matrix

### 5. Feature Importance Analysis

Analyzed feature importance to identify the variables that contribute most to churn prediction.

### 6. Model Persistence

Saved the trained model using Joblib for future predictions.

---

## Key Insights

* Customers with shorter tenure are more likely to churn.
* Customers with higher monthly charges show higher churn rates.
* Month-to-month contracts are associated with increased churn.
* Contract type, tenure, and billing characteristics are strong predictors of customer churn.

---

## Repository Structure

```text
churn_prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   └── churn_model.pkl
│
├── notebooks/
│   └── churn_eda_model.ipynb
│
├── reports/
│   └── insights.md
│
├── src/
│   ├── train_model.py
│   ├── predict.py
│   └── data_preprocessing.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Installation

Detailed project documentation is available in the [`docs/`](docs/index.md) site.

Clone the repository:

```bash
git clone <repository-url>
cd churn_prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Train the model:

```bash
make train
```

Train the Random Forest challenger:

```bash
make train-random-forest
```

Evaluate the Decision Tree:

```bash
make evaluate
```

Evaluate the Random Forest:

```bash
make evaluate-random-forest
```

Run predictions:

```bash
python src/predict.py
```

Start the prediction API using the Decision Tree:

```bash
make api
```

By default, the API serves the model recorded in `models/champion.json`.

Use the Random Forest instead:

```bash
API_MODEL_VARIANT=random_forest make api
```

The API exposes `/health`, `/ready`, `POST /predict`, and `POST /predict/batch`. Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) after the service starts.

Prediction observations are appended to `reports/predictions.jsonl`. Summarize them with:

```bash
make monitor
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d @customer.json
```

---

## Future Improvements

* Deploy the model as a web application
* Perform cross-validation for improved robustness

---

## Author
Otun Gideon 

Machine Learning project developed as part of a customer churn prediction study using Decision Trees, Random Forests, and exploratory data analysis.
