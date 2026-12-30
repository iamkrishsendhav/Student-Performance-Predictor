"""Reproducible model comparison, holdout evaluation, and artifact creation."""

import json
from pathlib import Path

import joblib
import sklearn
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .evaluation import calculate_regression_metrics
from .preprocessing import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMN,
    build_preprocessor,
    load_dataset,
    split_features_target,
)

DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "models" / "student_performance_pipeline.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
RANDOM_STATE = 42


def build_model_candidates(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Return a small, varied set of regression models for fair comparison."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=random_state,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        ),
    }


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> dict:
    """Compare candidates, evaluate the selected pipeline, and save it."""
    dataframe = load_dataset(dataset_path)
    features, target = split_features_target(dataframe)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    cross_validation = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    candidate_results = {}
    candidate_pipelines = {}

    for model_name, estimator in build_model_candidates().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cross_validation,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )
        fold_mae = [-float(score) for score in scores]
        candidate_results[model_name] = {
            "mean_mae": sum(fold_mae) / len(fold_mae),
            "std_mae": (
                sum((score - sum(fold_mae) / len(fold_mae)) ** 2 for score in fold_mae)
                / len(fold_mae)
            )
            ** 0.5,
        }
        candidate_pipelines[model_name] = pipeline

    selected_name = min(
        candidate_results,
        key=lambda name: candidate_results[name]["mean_mae"],
    )
    selected_pipeline = candidate_pipelines[selected_name]
    selected_pipeline.fit(X_train, y_train)
    predictions = selected_pipeline.predict(X_test)
    test_metrics = calculate_regression_metrics(y_test, predictions)

    final_pipeline = clone(selected_pipeline).fit(features, target)
    artifact_path = Path(artifact_path)
    metadata_path = Path(metadata_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, artifact_path)

    metadata = {
        "model_name": selected_name,
        "target": TARGET_COLUMN,
        "features": list(FEATURE_COLUMNS),
        "excluded_columns": ["G1", "G2", "absences"],
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "dataset_rows": int(len(dataframe)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "artifact_training_rows": int(len(features)),
        "scikit_learn_version": sklearn.__version__,
        "cross_validation": candidate_results,
        "test_metrics": test_metrics,
        "holdout_predictions": {
            "actual": [float(value) for value in y_test],
            "predicted": [float(value) for value in predictions],
        },
    }

    estimator = final_pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        transformed_features = (
            final_pipeline.named_steps["preprocessor"].get_feature_names_out()
        )
        metadata["feature_importance"] = [
            {"feature": str(feature), "importance": float(importance)}
            for feature, importance in zip(
                transformed_features,
                estimator.feature_importances_,
            )
        ]

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return metadata


def main() -> None:
    """Run model comparison and print the measured results."""
    metadata = train_and_evaluate()
    print(f"Selected model: {metadata['model_name']}")
    print(f"Dataset rows: {metadata['dataset_rows']}")
    print("Holdout metrics:")
    for metric, value in metadata["test_metrics"].items():
        print(f"  {metric.upper()}: {value:.4f}")
    print(f"Saved pipeline: {DEFAULT_ARTIFACT_PATH}")
    print(f"Saved evaluation metadata: {DEFAULT_METADATA_PATH}")


if __name__ == "__main__":
    main()
