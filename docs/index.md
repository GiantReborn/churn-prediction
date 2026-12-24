# Churn_Predict

Customer churn prediction with reproducible data processing, multiple model variants, evaluation, and API deployment.

This project predicts whether a Telco customer is likely to churn.

It maintains two model variants:

- Decision Tree baseline
- Random Forest challenger

The project uses DVC for pipeline reproducibility, MLflow for experiment tracking, FastAPI for serving, and Docker for deployment.

## End-to-end flow

```text
Versioned data → preprocessing → train models → evaluate → compare → champion → API
```

## Common commands

```bash
make dvc-repro
make train
make train-random-forest
make evaluate
make evaluate-random-forest
make compare-models
make api
```
