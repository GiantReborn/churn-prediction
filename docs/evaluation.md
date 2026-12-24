# Evaluation and model comparison

Evaluation calculates accuracy, precision, recall, and F1 score on the held-out test set. It also creates feature-importance, permutation-importance, and training/validation/test charts.

Evaluate each model independently:

```bash
make evaluate
make evaluate-random-forest
```

Compare the resulting reports and select a champion:

```bash
make compare-models
```

The comparison writes:

```text
reports/model_comparison.csv
models/champion.json
```

The current promotion metric is F1 score. In a production setting, this should be reviewed against the cost of missed churners and unnecessary retention actions.
