"""Exercise failure paths and sensitivity routes without training a model."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from load_model_data import model_batches
from prepare_final import NAMES,read,dump


def checks(root):
    config=read(root/"split_config.json")
    fit=read(root/"fit_config.json")
    def reject(**kwargs):
        try:next(model_batches(root,**kwargs))
        except ValueError:return
        raise AssertionError(kwargs)
    reject(resolution="invalid")
    reject(resolution="monthly",target="target_monthly_mid_mean")
    reject(resolution="daily",fold=4)
    reject(resolution="weekly",minimum=2)
    reject(resolution="monthly",min_coverage=.25)
    reject(resolution="daily",all_horizons=True)
    with TemporaryDirectory() as tmp:
        temp=Path(tmp)
        for n in ("split_config.json","fit_config.json",NAMES["monthly"],"common_monthly_features.parquet"):
            (temp/n).symlink_to((root/n).resolve())
        schema=read(root/"feature_schema.json")
        schema["resolutions"]["monthly"]["base_X"].append("column_does_not_exist")
        dump(temp/"feature_schema.json",schema)
        try:next(model_batches(temp,"monthly",split="validation"))
        except ValueError as e:assert "Eksik izinli" in str(e)
        else:raise AssertionError("Missing feature accepted.")
    checks=[]
    for res,thresholds in [("weekly",(3,4,5)),("monthly",(.3,.4,.5,.6))]:
        args="minimum" if res=="weekly" else "min_coverage"
        wanted=["split","reference_date","target_observation_count","target_start_date","target_end_date","complete_archive_target",
                *[f"cv_fold_{n}" for n in (1,2,3)]]
        wanted+=["target_weekly_mid_mean"] if res=="weekly" else ["target_observed_sections","target_monthly_mid_mean"]
        frame=pd.read_parquet(root/NAMES[res],columns=wanted)
        for threshold in thresholds:
            x,y,m=next(model_batches(root,res,split="validation",**{args:threshold}))
            if res=="weekly":
                mask=frame.target_observation_count.ge(threshold)&frame.target_weekly_mid_mean.notna()
                assert m.target_observation_count.ge(threshold).all()
            else:
                days=(frame.target_end_date-frame.target_start_date).dt.days+1
                mask=frame.target_observation_count.ge(np.ceil(days*threshold))&frame.target_observed_sections.ge(3)&frame.target_monthly_mid_mean.notna()
                period=(m.target_end_date-m.target_start_date).dt.days+1
                assert m.target_observation_count.ge(np.ceil(period*threshold)).all() and m.target_observed_sections.ge(3).all()
            # Sensitivity defaults share the same fit cutoff only if it is safe for every development scope.
            for scope in ("final_validation",*[f"cv_fold_{n}" for n in (1,2,3)]):
                f=fit[res][scope]
                eligible=mask&frame[f["membership_column"]].eq("validation")
                first=frame.loc[eligible,"reference_date"].min()
                assert pd.Timestamp(f["model_fit_date"])<=first
            checks.append(dict(resolution=res,threshold=threshold,validated_batch=len(x),status="passed"))
    pd.DataFrame(checks).to_csv(root/"sensitivity_loader_checks.csv",index=False)
    dump(root/"negative_checks.json",dict(invalid_requests_rejected=6,missing_allowed_feature_rejected=1,
         sensitivity_routes=len(checks),status="passed"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    checks(p.parse_args().out)
