# MLOps workflow

## DVC

DVC tracks processed data, model outputs, reports, and pipeline dependencies:

```bash
make dvc-repro
make dvc-dag
make dvc-status
```

## MLflow

MLflow tracks training runs, parameters, metrics, system metrics, plots, and model artifacts:

```bash
make mlflow
```

Then open `http://localhost:5000`.

## Champion selection

`make compare-models` produces a champion manifest. The API defaults to that champion, while a specific variant can be selected with:

```bash
API_MODEL_VARIANT=decision_tree make api
API_MODEL_VARIANT=random_forest make api
```
