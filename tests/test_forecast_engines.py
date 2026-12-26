from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from common.inference import classification_engine as cls
from common.inference import forecast_service as service
from common.inference import integration_runtime as rt
from common.inference import model_registry as registry
from common.inference import regression_engine as reg
from common.inference.clustering_service import get_product_cluster
from common.inference.forecast_cache import ForecastCache, key_for
from common.inference.inference_snapshot import fx_at, fx_grid

coverage = pd.read_csv(rt.ROOT / "reports/integration/data_update_final/complete_forecast_products.csv")
FULL = coverage.loc[coverage.all_supervised_cluster].iloc[0].series_id
MIN_ONLY = coverage.loc[coverage.monthly_min & ~coverage.monthly_max].iloc[0].series_id
DAILY_ONLY = coverage.loc[coverage.daily_min & coverage.daily_max &
                          ~coverage[["weekly_min","weekly_max","monthly_min","monthly_max",
                                     "short_term_direction","weekly_direction","monthly_direction"]].any(axis=1)].iloc[0].series_id
NO_CLUSTER = coverage.loc[coverage.all_supervised & coverage.cluster_id.isna()].iloc[0].series_id


class ForecastEngineTests(unittest.TestCase):
    def test_regression_calendars_and_archive(self):
        archived = pd.read_csv(rt.ROOT / "reports/integration/data_update_final/price_pair_smoke.csv.gz")
        for method, res, count, origin in (
            (reg.predict_daily, "daily", 7, "2026-12-05"),
            (reg.predict_weekly, "weekly", 4, "2026-12-05"),
            (reg.predict_monthly, "monthly", 6, "2026-12-01"),
        ):
            result = method(FULL)
            self.assertEqual(result["forecast_origin"], origin)
            frame = pd.DataFrame(result["rows"])
            self.assertEqual(frame.horizon.tolist(), list(range(1, count + 1)))
            expected = archived.loc[archived.series_id.eq(FULL) & archived.resolution.eq(res) &
                                    archived.reference_date.eq(origin)].sort_values("horizon")
            self.assertEqual(frame.target_start.tolist(), expected.target_start_date.tolist())
            self.assertEqual(frame.target_end.tolist(), expected.target_end_date.tolist())
            for column, archive in (("raw_predicted_min","raw_prediction_min"), ("raw_predicted_max","raw_prediction_max"),
                                    ("predicted_min","corrected_min"), ("predicted_max","corrected_max"), ("predicted_mid","corrected_midpoint")):
                np.testing.assert_allclose(frame[column], expected[archive], atol=1e-8, rtol=1e-7)
        self.assertEqual(reg.pair_prices(12,7),(7,12,9.5))
        self.assertEqual(reg.pair_prices(-3,2),(0,2,1))
        self.assertEqual(reg.pair_prices(-3,None),(0,None,None))
        self.assertEqual(reg.pair_prices(None,2),(None,2,None))
        self.assertEqual(reg.pair_prices(float("inf"),2),(None,2,None))

    def test_classification_policy_and_saved_fixtures(self):
        for call, model, n in ((cls.predict_short_term_direction,"short_term_direction",1),
                                (cls.predict_weekly_direction,"weekly_direction",4),
                                (cls.predict_monthly_direction,"monthly_direction",6)):
            result = call(FULL)["rows"]
            item = rt.inventory()[model]
            path = (rt.ROOT/item["path"]).parent
            registry.final_classification_inference.verify(path)
            _, meta = registry.package(model)
            self.assertEqual(meta["class_order"], [0,1,2])
            self.assertEqual(len(result), n)
            self.assertEqual(len({(x["reference_start"],x["reference_end"]) for x in result}),1)
            for row in result:
                self.assertEqual(row["predicted_class"], ("DOWN","FLAT","UP")[row["predicted_class_id"]])
                self.assertAlmostEqual(sum(row["probabilities"].values()),1,places=6)
                for label, w in zip(("DOWN","FLAT","UP"),meta["weights"],strict=True):
                    self.assertAlmostEqual(row["weighted_decision_scores"][label], row["probabilities"][label]*w)
                self.assertEqual(max(row["weighted_decision_scores"],key=row["weighted_decision_scores"].get),row["predicted_class"])
            if model=="short_term_direction": self.assertIsNone(result[0]["horizon"])
            if model=="monthly_direction": self.assertEqual(result[0]["reference_start"],"2026-11-01")

    def test_frozen_clusters(self):
        cats=[get_product_cluster(x) for x in rt.catalog().index]
        self.assertEqual(sum(x["cluster_id"]==0 for x in cats),35)
        self.assertEqual(sum(x["cluster_id"]==1 for x in cats),55)
        self.assertEqual(sum(x["status"]=="CLUSTER_NOT_AVAILABLE" for x in cats),141)
        self.assertEqual(get_product_cluster(NO_CLUSTER)["cluster_id"],None)
        self.assertEqual(get_product_cluster("not-a-series")["status"],"UNKNOWN_SERIES")
        self.assertEqual(get_product_cluster(FULL)["reference_period_end"],"2025-10-26")

    def test_combined_scenarios_and_json(self):
        full=service.get_product_forecast(FULL,use_cache=False)
        self.assertEqual(full["status"],"AVAILABLE")
        self.assertTrue(full["clustering"]["cluster_available"])
        self.assertEqual(full["forecast_origins"],{"daily":"2026-12-05","weekly":"2026-12-05","monthly":"2026-12-01"})
        self.assertEqual(full["display_date"],"2026-12-05")
        self.assertEqual(len(full["data_quality"]["hal_publication_uncertainty"]["unknown_dates"]),22)
        partial=service.get_product_forecast(MIN_ONLY,use_cache=False)
        self.assertEqual(partial["status"],"PARTIALLY_AVAILABLE")
        self.assertTrue(all(r["predicted_min"] is not None and r["predicted_max"] is None and r["predicted_mid"] is None for r in partial["regression"]["monthly"]))
        daily=service.get_product_forecast(DAILY_ONLY,use_cache=False)
        self.assertEqual(daily["status"],"PARTIALLY_AVAILABLE")
        self.assertTrue(all(daily["availability"][k]["status"]=="AVAILABLE" for k in ("daily_min","daily_max")))
        self.assertIn(daily["availability"]["short_term_direction"]["status"],("INSUFFICIENT_HISTORY","UNSUPPORTED_SERIES"))
        self.assertIsNone(daily["classification"]["short_term"][0]["predicted_class"])
        invalid=service.get_product_forecast(FULL,monthly_origin="2026-12-02",use_cache=False)
        self.assertEqual(invalid["availability"]["monthly_max"]["status"],"INVALID_FORECAST_ORIGIN")
        self.assertEqual(invalid["availability"]["daily_min"]["status"],"AVAILABLE")
        self.assertEqual(service.get_product_forecast("not-a-series")["status"],"UNKNOWN_SERIES")
        self.assertEqual(service.get_product_forecast(FULL,snapshot_id="1990-01-01")["status"],"SNAPSHOT_UNAVAILABLE")
        for x in (full,partial,daily,invalid):json.dumps(x,allow_nan=False)

    def test_no_direction_from_price_and_isolated_failure(self):
        original=registry.package
        def selective(model_id):
            if model_id=="monthly_max":
                raise FileNotFoundError("private data")
            return original(model_id)
        with patch.object(registry,"package",side_effect=selective), self.assertLogs("common.inference.task_execution",level="ERROR"):
            response=service.get_product_forecast(FULL,use_cache=False)
        self.assertEqual(response["availability"]["monthly_max"]["status"],"MODEL_UNAVAILABLE")
        self.assertEqual(response["availability"]["monthly_direction"]["status"],"AVAILABLE")
        self.assertEqual(response["availability"]["daily_max"]["status"],"AVAILABLE")
        self.assertNotIn("private data",json.dumps(response))

    def test_history_and_asof_inputs(self):
        history=service.get_product_history(FULL,"2026-11-24","2026-11-30")
        self.assertEqual([r["date"] for r in history["rows"]],["2026-11-24","2026-11-25"])
        raw=rt.clean_history()
        fx=fx_grid(rt.ROOT)
        for date in ("2026-11-01","2026-12-01","2026-12-05"):
            day=pd.Timestamp(date)
            task="daily_max" if date.endswith("05") else "monthly_max"
            before=rt.build_inference_features(FULL,day,task)
            rt.generated_history.cache_clear()
            with patch.object(rt,"clean_history",return_value=raw.loc[raw.date.lt(day)]):
                with patch("common.inference.inference_snapshot.fx_grid",return_value=fx.loc[fx.index<=day]):
                    after=rt.build_inference_features(FULL,day,task)
            rt.generated_history.cache_clear()
            pd.testing.assert_frame_equal(before["features"],after["features"])
            self.assertLess(after["last_observation_date"], day)
            self.assertLess(after["fx_observation_date"],day)
        self.assertEqual(fx_at(pd.Timestamp("2026-12-01"),"monthly",rt.ROOT)["fx_observation_date"],pd.Timestamp("2026-11-30"))
        self.assertEqual(service.get_product_forecast(FULL,daily_origin="2026-12-06",use_cache=False)["availability"]["daily_max"]["status"],"DATA_STALE")

    def test_cache_integrity_and_version_isolation(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/"test.sqlite3"
            cache=ForecastCache(path)
            with patch.object(service,"_cache",return_value=cache):
                first=service.get_product_forecast(FULL)
                with patch.object(service,"_compute",side_effect=AssertionError("cache miss")):
                    self.assertEqual(first,service.get_product_forecast(FULL))
                direct=service.get_product_forecast(FULL,use_cache=False)
                for field in ("regression","classification","clustering","availability"):
                    self.assertEqual(first[field],direct[field])
                identity=service._cache_key(FULL,service._origin_options({}))
                for v in ("other-snapshot","other-model","other-schema"):
                    self.assertIsNone(cache.get(key_for([identity,v])))
                with patch.object(service,"SCHEMA_VERSION","float-v2"):
                    self.assertNotEqual(identity,service._cache_key(FULL,service._origin_options({})))
                with patch.object(service,"_versions",return_value={"fake-model-hash":42}):
                    self.assertIsNone(cache.get(service._cache_key(FULL,service._origin_options({}))))
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("UPDATE forecasts SET payload=?", ("broken",))
                self.assertIsNone(cache.get(identity))
                self.assertEqual(first["regression"],service.get_product_forecast(FULL)["regression"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

