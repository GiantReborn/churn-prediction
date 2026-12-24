"""Compare evaluated model variants and select the deployment champion."""

from churn_prediction.models.comparison import compare_and_promote


if __name__ == "__main__":
    result = compare_and_promote()
    print(f"Champion: {result['champion']} ({result['selection_score']:.4f} F1)")
