"""Print a summary of predictions observed by the API."""

import json

from churn_prediction.monitoring import summarize_predictions


if __name__ == "__main__":
    print(json.dumps(summarize_predictions(), indent=2))
