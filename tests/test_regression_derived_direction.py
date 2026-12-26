"""Small regression-direction contract tests. No model fitting."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from common.inference import regression_derived_direction as direction
classify_price_direction, derive, DAY = direction.classify_price_direction, direction.derive, direction.DAY

CONTEXT={"regression_model_versions":"fixture","data_snapshot_date":"2025-02-28"}


def case(task, low=104., high=106.):
    origin=pd.Timestamp("2025-03-01")
    n={"short_term":7,"weekly":4,"monthly":6}[task]
    h=pd.Series(np.arange(1,n+1))
    if task=="monthly":
        start=pd.Series(pd.date_range(origin,periods=n,freq="MS"))
        end=start+pd.offsets.MonthEnd(0)
        first=origin-pd.offsets.MonthBegin(1)
    else:
        stride=1 if task=="short_term" else 7
        start=origin+pd.to_timedelta((h-1)*stride+1,unit="D")
        end=start+(stride-1)*DAY
        first=origin-7*DAY
    f=pd.DataFrame({"series_id":"series","forecast_origin":origin,"horizon":h,"target_start":start,"target_end":end,
                    "raw_min":low,"raw_max":high})
    r=pd.DataFrame([{"series_id":"series","forecast_origin":origin,"reference_period_start":first,
        "reference_period_end":origin-DAY,"reference_mid_price":100.,"reference_observations":20 if task=="monthly" else 7,
        "reference_sections":4}])
    return f,r


class DirectionTest(unittest.TestCase):
    def test_classes_at_and_around_boundaries(self):
        for task,price,goal in [("short_term",110,2),("short_term",90,0),("short_term",102,1),
                  ("short_term",103,1),("short_term",97,1),("monthly",105,1),("monthly",95,1),
                  ("monthly",106,2),("monthly",94,0)]:
            with self.subTest(task=task,price=price):
                self.assertEqual(classify_price_direction(100,price,task),goal)

    def test_invalid_reference(self):
        for p in [0,-1,np.nan]:
            f,r=case("weekly")
            r["reference_mid_price"]=p
            self.assertEqual(set(derive(f,r,"weekly",**CONTEXT).forecast_status),{"INVALID_REFERENCE"})

    def test_missing_bounds_and_nonfinite(self):
        for c in ("raw_min","raw_max"):
            f,r=case("short_term")
            f.loc[0,c]=np.nan
            x=derive(f,r,"short_term",**CONTEXT)
            self.assertEqual(x.forecast_status.iloc[0],"MISSING_PREDICTION")
            self.assertTrue(x.direction_class.isna().all())
        f,r=case("weekly")
        f.loc[0,"raw_min"]=np.inf
        self.assertEqual(derive(f,r,"weekly",**CONTEXT).forecast_status.iloc[0],"INVALID_PRICE")

    def test_incomplete_and_duplicate(self):
        f,r=case("short_term")
        self.assertEqual(derive(f.iloc[:6],r,"short_term",**CONTEXT).forecast_status.iloc[0],"INCOMPLETE_HORIZON")
        self.assertEqual(derive(f.iloc[:0],r,"short_term",**CONTEXT).forecast_status.iloc[0],"INCOMPLETE_HORIZON")
        with self.assertRaises(ValueError):
            derive(pd.concat([f,f.iloc[:1]]),r,"short_term",**CONTEXT)

    def test_correction_matches_frozen_policy(self):
        f,r=case("weekly",110,90)
        x=derive(f,r,"weekly",**CONTEXT)
        self.assertEqual(x.predicted_min_price.iloc[0],90)
        self.assertEqual(x.predicted_max_price.iloc[0],110)
        self.assertEqual(x.direction_class.iloc[0],1)
        f,r=case("weekly",-2,100)
        self.assertEqual(derive(f,r,"weekly",**CONTEXT).predicted_min_price.iloc[0],0)

    def test_single_reference_and_vectorized_results(self):
        for task,n in [("weekly",4),("monthly",6)]:
            f,r=case(task)
            g=derive(f,r,task,**CONTEXT)
            self.assertEqual(g.horizon.tolist(),list(range(1,n+1)))
            self.assertEqual(g.reference_mid_price.tolist(),[100]*n)
            self.assertEqual(g.direction_class.tolist(),
                [derive(f.iloc[[i]],r,task,**CONTEXT).direction_class.iloc[0] for i in range(n)])

    def test_future_observations_have_no_effect(self):
        f,r=case("short_term")
        pd.testing.assert_frame_equal(derive(f,r,"short_term",**CONTEXT),
             derive(f.assign(actual_price=np.arange(len(f))*1e8),r,"short_term",**CONTEXT))

    def test_reference_and_alignment_guards(self):
        f,r=case("monthly")
        r["reference_sections"]=2
        self.assertTrue(derive(f,r,"monthly",**CONTEXT).direction_class.isna().all())
        f,r=case("weekly")
        r["reference_period_end"]+=DAY
        self.assertEqual(set(derive(f,r,"weekly",**CONTEXT).forecast_status),{"ALIGNMENT_ERROR"})


if __name__=="__main__":
    unittest.main(verbosity=2)



