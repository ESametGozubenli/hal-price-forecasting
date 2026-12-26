from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import quote
import json
import unittest
from fastapi.testclient import TestClient
from app.config import settings
from app.main import app, create_app
from app.schemas import ProductForecast
from app.routes import MANDALINA
from common.inference import forecast_service as motor
from common.inference.forecast_cache import ForecastCache
import pandas as pd

coverage = pd.read_csv(motor.rt.ROOT / "reports/integration/data_update_final/complete_forecast_products.csv")
daily_only = coverage.loc[coverage.daily_min & coverage.daily_max & ~coverage[["weekly_min", "weekly_max", "monthly_min", "monthly_max",
                                "short_term_direction", "weekly_direction", "monthly_direction"]].any(axis=1)].iloc[0].series_id
min_only = coverage.loc[coverage.monthly_min & ~coverage.monthly_max].iloc[0].series_id
no_cluster = coverage.loc[coverage.all_supervised & coverage.cluster_id.isna()].iloc[0].series_id


def path(series=MANDALINA):
    return f"/api/products/{quote(series, safe='')}"


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = TestClient(app, raise_server_exceptions=False)
        cls.client = cls.session.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.session.__exit__(None, None, None)

    def get(self, url, params=None):
        response = self.client.get(url, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        json.dumps(body, allow_nan=False)
        return body

    def test_health_products_and_categories(self):
        self.assertEqual(self.get("/api/health")["available_models"], 9)
        self.assertFalse(self.get("/api/health")["live"])
        data = self.get("/api/products")
        self.assertEqual((data["total"], len(data["items"])), (231, 30))
        self.assertEqual(self.get("/api/products", {"full_forecast_only":"true"})["total"], 78)
        self.assertEqual(self.get("/api/products", {"cluster_available":"true"})["total"], 90)
        self.assertTrue(self.get("/api/products", {"search":"sarimsak"})["items"])
        self.assertTrue(self.get("/api/products", {"search":MANDALINA})["items"])
        cats = self.get("/api/categories")
        self.assertEqual({x["category"] for x in cats}, {"Sebze","Meyve","İthal Ürünler"})
        self.assertEqual(sum(x["series_count"] for x in cats),231)
        item = self.get(path())
        self.assertEqual(item["series_id"], MANDALINA)
        self.assertNotEqual(item["product_id"], MANDALINA)
        self.assertEqual(item["last_observation_date"], "2026-12-04")

    def test_history_calendar_and_clipping(self):
        arg = {"start_date":"2026-11-24","end_date":"2026-11-30"}
        daily = self.get(path()+"/history",arg)
        self.assertEqual([r["date"] for r in daily["rows"]], ["2026-11-24","2026-11-25"])
        week = self.get(path()+"/history",arg|{"resolution":"weekly"})["rows"][0]
        self.assertEqual((week["period_start"],week["period_end"],week["observation_count"]),
                         ("2026-11-23","2026-11-29",2))
        self.assertAlmostEqual(week["coverage"],2/7)
        month = self.get(path()+"/history",arg|{"resolution":"monthly"})["rows"][0]
        self.assertAlmostEqual(month["coverage"],2/30)
        self.assertEqual(month["mean_min_price"], sum(x["min_price"] for x in daily["rows"])/2)
        clipped = self.get(path()+"/history",{"end_date":"2026-12-20"})
        self.assertTrue(clipped["clipped"])
        self.assertEqual(clipped["end_date"],"2026-12-04")

    def test_forecast_matching_and_subroutes(self):
        with patch.object(motor, "_compute", side_effect=AssertionError("cache hit expected")):
            value = self.get(path()+"/forecast")
        ProductForecast.model_validate(value)
        expected = motor.get_product_forecast(MANDALINA)
        for key in expected:
            self.assertEqual(value[key], expected[key], key)
        for res,count in (("daily",7),("weekly",4),("monthly",6)):
            self.assertEqual(len(self.get(path()+"/forecast/"+res)["rows"]), count)
        self.assertEqual(value["regression"]["daily"][0]["target_start"],"2026-12-06")
        self.assertEqual([x["target_start"] for x in value["regression"]["monthly"]],
                         ["2026-12-01","2027-01-01","2027-02-01","2027-03-01","2027-04-01","2027-05-01"])
        self.assertEqual(value["availability"]["monthly_max"]["fx_observation_date"],"2026-11-30")
        self.assertLess(value["availability"]["monthly_max"]["last_observation_date"],"2026-12-01")
        self.assertNotEqual(value["responded_at"],value["generated_at"])
        self.assertTrue(self.get(path()+"/availability")["all_ml"])
        self.assertEqual(self.get(path()+"/cluster")["cluster_label"],"Hareketli")

    def test_independent_direction_and_missing_values(self):
        from common.inference import regression_derived_direction
        with patch.object(regression_derived_direction,"derive",side_effect=AssertionError("alternate policy called")):
            output = self.get(path()+"/direction")["classification"]
        self.assertEqual([len(output[x]) for x in ("short_term","weekly","monthly")],[1,4,6])
        self.assertIsNone(output["short_term"][0]["horizon"])
        for name,rows in output.items():
            for row in rows:
                self.assertEqual(row["predicted_class"], ("DOWN","FLAT","UP")[row["predicted_class_id"]])
                self.assertAlmostEqual(sum(row["probabilities"].values()),1,places=6)
                self.assertEqual(row["predicted_class"],max(row["weighted_decision_scores"],key=row["weighted_decision_scores"].get))
                if name=="weekly":
                    self.assertIn("weekly_direction:frozen",row["decision_policy_id"])
        for sid in (daily_only, min_only, no_cluster):
            self.get(path(sid))
            self.get(path(sid)+"/history")
            self.get(path(sid)+"/availability")
            self.get(path(sid)+"/cluster")
        partial = self.get(path(min_only)+"/forecast/monthly")["rows"][0]
        self.assertIsNotNone(partial["predicted_min"])
        self.assertIsNone(partial["predicted_max"])
        self.assertIsNone(partial["predicted_mid"])
        missing = self.get(path(daily_only)+"/direction")["classification"]["short_term"][0]
        self.assertIsNone(missing["predicted_class_id"])
        self.assertIsNone(missing["probabilities"])
        self.assertFalse(self.get(path(no_cluster)+"/cluster")["cluster_available"])

    def test_market_metadata_and_openapi(self):
        summary=self.get("/api/market/summary")
        self.assertEqual(summary["short_term_direction"], {"DOWN":29,"FLAT":0,"UP":51,"UNAVAILABLE":151})
        self.assertEqual(summary["full_pairs"],{"daily":227,"weekly":85,"monthly":81})
        self.assertEqual(summary["all_ml"],62)
        metadata=self.get("/api/metadata")
        self.assertEqual((metadata["hal_rows"], metadata["fx_currency_records"]), (309567,5442))
        self.assertEqual(len(metadata["publication_uncertainty"]["unknown_dates"]),22)
        self.assertEqual(len(metadata["models"]),9)
        self.assertNotIn("C:\\Users",json.dumps(metadata))
        self.assertEqual(len(self.get("/openapi.json")["paths"]),14)
        self.assertEqual(self.client.get("/docs").status_code,200)

    def test_errors_and_cors(self):
        for endpoint,args,status,code in (
            (path("not-a-series"),{},404,"UNKNOWN_SERIES"),
            (path()+"/history",{"start_date":"2026-11-30","end_date":"2026-11-01"},422,"INVALID_DATE_RANGE"),
            (path()+"/history",{"resolution":"annual"},422,"INVALID_REQUEST"),
            (path()+"/history",{"start_date":"tomorrow"},422,"INVALID_REQUEST"),
            (path()+"/forecast/monthly",{"forecast_origin":"2026-12-02"},422,"INVALID_FORECAST_ORIGIN"),
            (path()+"/forecast",{"daily_origin":"2026-12-06"},422,"DATA_STALE"),
            (path()+"/forecast",{"snapshot_id":"bad"},404,"SNAPSHOT_UNAVAILABLE"),
            ("/api/products",{"page_size":101},422,"INVALID_REQUEST"),
        ):
            response=self.client.get(endpoint,params=args)
            self.assertEqual(response.status_code,status,response.text)
            self.assertEqual(response.json()["error"]["code"],code)
        for origin in settings().origins:
            r=self.client.options("/api/products",headers={"Origin":origin,"Access-Control-Request-Method":"GET"})
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.headers["access-control-allow-origin"],origin)
        blocked=self.client.options("/api/products",headers={"Origin":"https://example.org","Access-Control-Request-Method":"GET"})
        self.assertNotIn("access-control-allow-origin",blocked.headers)
        self.assertIn("application/json",self.client.get("/api/products").headers["content-type"])
        with TestClient(create_app(replace(settings(),snapshot_id="unknown"))) as c:
            self.assertEqual(c.get("/api/health").status_code,503)
            self.assertEqual(c.get("/api/products").status_code,503)
        with patch.object(app.state.ml,"product",side_effect=RuntimeError("SECRET_LOCAL_PATH")):
            failure=self.client.get(path())
        self.assertEqual(failure.status_code,500)
        self.assertNotIn("SECRET_LOCAL_PATH",failure.text)

    def test_cache_miss_real_inference_and_concurrent_requests(self):
        expected=motor.get_product_forecast(MANDALINA)
        with TemporaryDirectory() as directory:
            cache=ForecastCache(Path(directory)/"forecast.sqlite3")
            with patch.object(app.state.ml,"cache",cache), patch.object(motor,"_cache",return_value=cache):
                from lightgbm import LGBMRegressor
                from catboost import CatBoostRegressor, CatBoostClassifier
                from sklearn.pipeline import Pipeline
                from sklearn.linear_model import LogisticRegression
                with ExitStack() as guards:
                    for cls in (LGBMRegressor, CatBoostRegressor, CatBoostClassifier, Pipeline, LogisticRegression):
                        guards.enter_context(patch.object(cls,"fit",side_effect=AssertionError("fit is prohibited")))
                    guards.enter_context(patch.object(Pipeline,"fit_transform",side_effect=AssertionError("fit_transform is prohibited")))
                    first=self.get(path()+"/forecast")
                self.assertEqual(first["availability"],expected["availability"])
                self.assertEqual(first["classification"],expected["classification"])
                for section,rows in first["regression"].items():
                    for row, other in zip(rows,expected["regression"][section],strict=True):
                        self.assertAlmostEqual(row["predicted_min"],other["predicted_min"],places=7)
                        self.assertAlmostEqual(row["predicted_max"],other["predicted_max"],places=7)
                with patch.object(motor,"_compute",side_effect=AssertionError("cache hit expected")):
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        results=list(pool.map(lambda _:self.get(path()+"/forecast"),range(8)))
                self.assertTrue(all(x["generated_at"]==first["generated_at"] for x in results))


if __name__=="__main__":
    unittest.main(verbosity=2)
