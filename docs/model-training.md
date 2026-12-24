# Model training

Training is controlled by `params.yaml` and implemented through a shared model factory.

Train the Decision Tree:

```bash
make train
```

Train the Random Forest challenger:

```bash
make train-random-forest
```

Each training run logs parameters, cross-validation scores, learning curves, hyperparameter-search visualizations, system metrics, search results, and the model artifact to MLflow. Random Forest runs also log cross-validated F1 by number of trees.

Models are kept separate:

```text
models/churn_model.pkl
models/random_forest_model.pkl
```
