import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from member2_classification.prediction import (
    predict_activity,
    extract_window_features,
    model_package
)


BASE_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = BASE_DIR / "test_examples"


class TestMember2Prediction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.window = pd.read_csv(
            EXAMPLES_DIR / "real_sensor_window.csv"
        )

        with open(
            EXAMPLES_DIR / "real_sensor_test_metadata.json",
            encoding="utf-8"
        ) as file:
            cls.metadata = json.load(file)

    def test_real_window_shape(self):
        self.assertEqual(self.window.shape, (256, 18))

    def test_feature_extraction(self):
        features = extract_window_features(self.window)

        self.assertEqual(features.shape, (1, 108))
        self.assertEqual(
            list(features.columns),
            model_package["feature_names"]
        )
        self.assertTrue(
            np.isfinite(features.to_numpy()).all()
        )

    def test_real_window_prediction(self):
        result = predict_activity(self.window)

        self.assertEqual(
            result["activity_id"],
            self.metadata["predicted_activity_id"]
        )
        self.assertEqual(
            result["activity_name"],
            self.metadata["predicted_activity_name"]
        )
        self.assertEqual(
            len(result["class_scores"]),
            12
        )

        total = sum(
            item["score"]
            for item in result["class_scores"]
        )
        self.assertAlmostEqual(total, 1.0, delta=0.001)

    def test_numpy_input(self):
        dataframe_result = predict_activity(self.window)

        numpy_result = predict_activity(
            self.window.to_numpy(dtype=np.float32)
        )

        self.assertEqual(
            dataframe_result["activity_id"],
            numpy_result["activity_id"]
        )
        self.assertEqual(
            dataframe_result["class_scores"],
            numpy_result["class_scores"]
        )

    def test_missing_sensor_column(self):
        column = model_package["sensor_features"][0]
        incomplete_window = self.window.drop(columns=[column])

        with self.assertRaises(ValueError):
            extract_window_features(incomplete_window)

    def test_wrong_window_size(self):
        invalid_window = self.window.iloc[:255]

        with self.assertRaises(ValueError):
            extract_window_features(invalid_window)

    def test_missing_sensor_value(self):
        invalid_window = self.window.copy()
        column = model_package["sensor_features"][0]
        invalid_window.loc[0, column] = np.nan

        with self.assertRaises(ValueError):
            extract_window_features(invalid_window)


if __name__ == "__main__":
    unittest.main()
