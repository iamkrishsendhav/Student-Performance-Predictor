"""Focused tests for schema validation, preprocessing, and prediction inputs."""

import unittest
from pathlib import Path

import pandas as pd

from src.prediction import load_model, predict_grade
from src.preprocessing import (
    CATEGORICAL_FEATURES,
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    ORDINAL_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    load_dataset,
    split_features_target,
)
from src.presentation import (
    DEFAULT_VALUES,
    DISPLAY_OPTIONS,
    FIELD_GROUPS,
    FIELD_LABELS,
    display_option,
)


class DatasetAndPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.features, cls.target = split_features_target(cls.dataset)

    def test_feature_groups_cover_only_the_29_candidate_inputs(self):
        self.assertEqual(len(FEATURE_COLUMNS), 29)
        grouped = (
            set(CATEGORICAL_FEATURES)
            | set(ORDINAL_FEATURES)
            | set(NUMERICAL_FEATURES)
        )
        self.assertEqual(grouped, set(FEATURE_COLUMNS))
        self.assertFalse(set(FEATURE_COLUMNS) & set(EXCLUDED_COLUMNS))
        self.assertNotIn(TARGET_COLUMN, FEATURE_COLUMNS)

    def test_dataset_loader_produces_expected_target_and_features(self):
        self.assertEqual(self.features.shape, (395, 29))
        self.assertEqual(len(self.target), len(self.features))
        self.assertTrue(self.target.between(0, 20).all())
        self.assertFalse(self.features.isna().any().any())

    def test_preprocessor_handles_unseen_category_and_ordinal_value(self):
        preprocessor = build_preprocessor()
        preprocessor.fit(self.features.iloc[:100])

        unseen = self.features.iloc[[100]].copy()
        unseen.loc[:, "school"] = "UNSEEN"
        unseen.loc[:, "failures"] = 99
        transformed = preprocessor.transform(unseen)

        self.assertEqual(transformed.shape[0], 1)
        self.assertTrue(pd.notna(transformed).all())

    def test_presentation_groups_and_labels_cover_exact_schema(self):
        grouped_features = [
            feature
            for _, features_in_group in FIELD_GROUPS
            for feature in features_in_group
        ]
        self.assertEqual(len(grouped_features), len(FEATURE_COLUMNS))
        self.assertEqual(set(grouped_features), set(FEATURE_COLUMNS))
        self.assertEqual(set(FIELD_LABELS), set(FEATURE_COLUMNS))

    def test_dropdown_labels_keep_original_dataset_values(self):
        self.assertEqual(set(DISPLAY_OPTIONS), set(FEATURE_COLUMNS) - {"age"})
        for feature, options in DISPLAY_OPTIONS.items():
            with self.subTest(feature=feature):
                observed_values = set(self.features[feature].unique())
                self.assertEqual(set(options), observed_values)
                self.assertIn(DEFAULT_VALUES[feature], options)
                for original_value, label in options.items():
                    self.assertEqual(display_option(feature, original_value), label)

        self.assertEqual(
            DISPLAY_OPTIONS["school"]["GP"],
            "School A (Original code: GP)",
        )
        self.assertEqual(
            DISPLAY_OPTIONS["school"]["MS"],
            "School B (Original code: MS)",
        )


class PredictionInputTests(unittest.TestCase):
    def test_missing_model_path_has_actionable_error(self):
        missing_path = Path(__file__).parent / "missing-model.joblib"
        with self.assertRaises(FileNotFoundError):
            load_model(missing_path)

    def test_prediction_rejects_missing_feature_before_model_call(self):
        incomplete = pd.DataFrame([{"age": 17}])
        with self.assertRaisesRegex(ValueError, "missing features"):
            predict_grade(object(), incomplete)

    def test_prediction_rejects_leakage_or_unexpected_feature(self):
        row = load_dataset().loc[:, FEATURE_COLUMNS].iloc[[0]].copy()
        row["G1"] = 10
        with self.assertRaisesRegex(ValueError, "unexpected features"):
            predict_grade(object(), row)


if __name__ == "__main__":
    unittest.main()
