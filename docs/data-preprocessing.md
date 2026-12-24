# Data and preprocessing

The raw Telco dataset is versioned with DVC. The reusable preprocessing implementation is in `src/churn_prediction/data/`.

`ChurnPreprocessor`:

1. Converts `TotalCharges` to numeric values.
2. Removes invalid rows and `customerID`.
3. Splits data with stratification.
4. Fits one-hot encoding on training data only.
5. Transforms training and test data using the fitted transformer.
6. Saves processed CSV files and `models/preprocessor.pkl`.

Run preprocessing independently:

```bash
make preprocess
```

The fitted preprocessor must be deployed with the model because API requests require the same feature transformation used during training.
