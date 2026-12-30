"""Model artifact loading and validated inference."""

from pathlib import Path

import joblib
import pandas as pd

from .preprocessing import FEATURE_COLUMNS, PROJECT_ROOT

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "student_performance_pipeline.joblib"


def load_model(path: Path = DEFAULT_MODEL_PATH):
    """Load the saved pipeline and verify its input schema."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model artifact was not found: {model_path}. "
            "Train it with `python -m src.train`."
        )

    model = joblib.load(model_path)
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None:
        raise ValueError("Saved model does not expose its expected feature names.")
    if tuple(model_features) != FEATURE_COLUMNS:
        raise ValueError("Saved model feature names do not match the project schema.")
    return model


def predict_grade(model, input_data: pd.DataFrame) -> float:
    """Predict one student's G3 after validating the input feature schema."""
    if input_data.empty:
        raise ValueError("Prediction input must contain one student row.")
    if len(input_data) != 1:
        raise ValueError("Prediction input must contain exactly one student row.")

    missing_features = sorted(set(FEATURE_COLUMNS) - set(input_data.columns))
    unexpected_features = sorted(set(input_data.columns) - set(FEATURE_COLUMNS))
    if missing_features:
        raise ValueError(
            "Prediction input is missing features: " + ", ".join(missing_features)
        )
    if unexpected_features:
        raise ValueError(
            "Prediction input contains unexpected features: "
            + ", ".join(unexpected_features)
        )

    ordered_input = input_data.loc[:, FEATURE_COLUMNS]
    return float(model.predict(ordered_input)[0])
