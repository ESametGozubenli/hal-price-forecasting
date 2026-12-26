from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.inference import integration_runtime as runtime


class IntegrationStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = runtime.list_products().series_id.iloc[0]

    def test_catalog(self):
        products = runtime.list_products()
        self.assertEqual(len(products), 231)
        self.assertEqual(products.product_id.nunique(), 220)
        self.assertEqual(products.observed_record_count.sum(), 309567)
        self.assertEqual(products.update_record_count.sum(), 2086)
        self.assertEqual(products.cluster_available.sum(), 90)
        self.assertTrue(products.series_id.is_unique)
        self.assertEqual(set(runtime.list_products(products.category.iloc[0]).category),
                         {products.category.iloc[0]})
        self.assertEqual(runtime.get_cluster_metadata("unknown")["status"], "UNKNOWN_SERIES")

    def test_daily_asof(self):
        for date, observation in (("2026-10-27", "2026-10-26"), ("2026-12-05", "2026-12-04")):
            for task in ("daily_min", "daily_max"):
                with self.subTest(date=date, task=task):
                    result = runtime.build_inference_features(self.series, date, task)
                    self.assertEqual(result["status"], "AVAILABLE")
                    self.assertLess(result["last_observation_date"], result["forecast_origin"])
                    self.assertEqual(len(result["features"]), 7)
                    self.assertTrue(runtime.validate_feature_schema(result["features"], task))
                    with self.assertRaises(ValueError):
                        runtime.validate_feature_schema(result["features"].iloc[:, ::-1], task)
                    if task == "daily_max":
                        self.assertEqual(result["fx_available_date"], pd.Timestamp(date))
                        self.assertEqual(result["fx_observation_date"], pd.Timestamp(observation))
        with patch.object(runtime, "fx_at", return_value={}):
            value = runtime.build_inference_features(self.series, "2026-12-05", "daily_max")
        self.assertEqual(value["status"], "MISSING_EXTERNAL_DATA")
        value = runtime.build_inference_features(self.series, "2026-12-06", "daily_min")
        self.assertEqual(value["status"], "DATA_STALE")

    def test_monthly_reference_and_parity(self):
        for date, fx in (("2026-11-01", "2026-10-30"), ("2026-12-01", "2026-11-30")):
            value = runtime.build_inference_features(self.series, date, "monthly_min")
            self.assertEqual(value["status"], "AVAILABLE")
            self.assertEqual(value["fx_observation_date"], pd.Timestamp(fx))
            self.assertLess(value["last_observation_date"], pd.Timestamp(date))
            self.assertIn("unknown_days", value["publication_warning"])
            self.assertEqual([x["horizon"] for x in value["targets"]], list(range(1, 7)))
            self.assertEqual(value["targets"][0]["target_start"], pd.Timestamp(date))
        archive = runtime.build_inference_features(self.series, "2026-10-01", "monthly_min")
        rebuilt = runtime.build_inference_features(self.series, "2026-10-01", "monthly_min", rebuild=True)
        pd.testing.assert_frame_equal(archive["features"], rebuilt["features"], rtol=1e-7, atol=1e-8)
        for day, status in (("2026-12-02", "INVALID_FORECAST_ORIGIN"), ("2027-01-01", "INVALID_REFERENCE_PERIOD")):
            value = runtime.build_inference_features(self.series, day, "monthly_min")
            self.assertEqual(value["status"], status)


if __name__ == "__main__":
    unittest.main(verbosity=2)
