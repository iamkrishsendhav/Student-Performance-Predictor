"""Dataset schema, validation, and leakage-safe preprocessing."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "student+performance"
    / "student"
    / "student-mat.csv"
)

TARGET_COLUMN = "G3"
EXCLUDED_COLUMNS = ("G1", "G2", "absences")

FEATURE_COLUMNS = (
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
)

CATEGORICAL_FEATURES = (
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
)

ORDINAL_FEATURES = (
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
)

NUMERICAL_FEATURES = ("age",)

# Observed values for failures are 0-3, although the bundled documentation
# describes the coding differently. Keep the observed order explicit.
ORDINAL_CATEGORIES = [
    [0, 1, 2, 3, 4],  # Medu
    [0, 1, 2, 3, 4],  # Fedu
    [1, 2, 3, 4],  # traveltime
    [1, 2, 3, 4],  # studytime
    [0, 1, 2, 3],  # failures
    [1, 2, 3, 4, 5],  # famrel
    [1, 2, 3, 4, 5],  # freetime
    [1, 2, 3, 4, 5],  # goout
    [1, 2, 3, 4, 5],  # Dalc
    [1, 2, 3, 4, 5],  # Walc
    [1, 2, 3, 4, 5],  # health
]

REQUIRED_COLUMNS = (
    *FEATURE_COLUMNS,
    *EXCLUDED_COLUMNS,
    TARGET_COLUMN,
)


def validate_dataset(dataframe: pd.DataFrame) -> None:
    """Raise a clear error if the dataset is empty, incomplete, or invalid."""
    if dataframe.empty:
        raise ValueError("The dataset contains no rows.")

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(dataframe.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    target = pd.to_numeric(dataframe[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError(f"{TARGET_COLUMN} contains missing or non-numeric values.")
    if not target.between(0, 20).all():
        raise ValueError(f"{TARGET_COLUMN} must contain grades between 0 and 20.")


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Read and validate the semicolon-separated UCI mathematics dataset."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file was not found: {dataset_path}")

    dataframe = pd.read_csv(dataset_path, sep=";", encoding="utf-8-sig")
    validate_dataset(dataframe)
    return dataframe


def split_features_target(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return only the 29 permitted inputs and the G3 prediction target."""
    validate_dataset(dataframe)
    features = dataframe.loc[:, FEATURE_COLUMNS].copy()
    target = pd.to_numeric(dataframe[TARGET_COLUMN], errors="raise").copy()
    return features, target


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing steps that will be fitted only on training data."""
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("ordinal", ordinal_pipeline, ORDINAL_FEATURES),
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ],
        remainder="drop",
    )
