"""Regression evaluation helpers."""

from math import sqrt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_regression_metrics(actual, predicted) -> dict[str, float]:
    """Calculate common regression metrics for actual and predicted grades."""
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have the same length.")
    if len(actual) == 0:
        raise ValueError("Cannot evaluate an empty set of predictions.")

    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }
