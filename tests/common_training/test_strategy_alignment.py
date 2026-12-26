from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from common.data.contracts import check_source_hashes,require_aligned,validate_contract
from common.data.dataset import DatasetSchema,select_features,validate
from common.data.eligibility import effective_observations
from common.evaluation.baselines import regression_reference
from common.evaluation.metrics import direction,shared_comparison
from common.evaluation.uncertainty import apply_monthly_intervals,calibrate_monthly,interval_metrics
from common.splitting.temporal import DAY,Fold,expected_windows,split_fold,target_window,validate_windows
from common.training.execution_plan import execution_plan
from common.training.training_runner import _config,application_training_rows,refit_application,run_training


def table(schema,items):
    rows=[]
    for origin,h,label,fields in items:
        start,end=target_window(origin,schema.resolution,h,schema.task,
                                monthly_origin_policy=schema.monthly_origin_policy)
        row=dict(series_id="001",category="sebze",forecast_origin=origin,target_start=start,
                 target_end=end,target_available_at=end+DAY,label=label,lag=1.0,**fields)
        if h is not None:
            row["horizon"]=h
        rows.append(row)
    return pd.DataFrame(rows)


def schema(resolution,task,observation=None,**kwargs):
    numeric=("lag",) if (resolution,task)==("daily","classification") else ("lag","horizon")
    return DatasetSchema(resolution,task,"label",numeric,(),observation_columns=observation or {},**kwargs)


def test_daily_classification_has_seven_day_membership():
    sc=schema("daily","classification")
    data=validate(table(sc,[("2024-01-01",None,1,{}),("2024-01-31",None,2,{})]),sc)
    _,evaluation,_=split_fold(data,sc,Fold("v","2024-01-01","2024-01-31","2024-02-01","2024-02-07"),"full")
    assert len(evaluation)==1 and "horizon" not in evaluation


def test_daily_regression_scores_only_observed_horizons():
    sc=schema("daily","regression",{"observed":"observed"})
    f=table(sc,[("2024-01-01",1,10,{"observed":True}),
                ("2024-01-31",1,11,{"observed":True}),("2024-01-31",2,12,{"observed":False})])
    _,out,meta=split_fold(validate(f,sc),sc,Fold("v","2024-01-01","2024-01-31","2024-02-01","2024-02-10"),"full")
    assert out.horizon.tolist()==[1] and meta["ineligible_evaluation_rows"]==1


def test_weekly_full_28_day_partition():
    sc=schema("weekly","regression")
    f=validate(table(sc,[("2024-01-01",1,10,{}),("2024-01-31",1,11,{}),("2024-02-05",1,12,{})]),sc)
    fold=Fold("v","2024-01-01","2024-01-31","2024-02-01","2024-02-28")
    _,out,_=split_fold(f,sc,fold,"full")
    assert out.forecast_origin.tolist()==[pd.Timestamp("2024-01-31")]


def test_monthly_horizon_membership_and_may_cutoff():
    sc=schema("monthly","regression",monthly_origin_policy="include_origin_month_on_first_day")
    f=validate(table(sc,[("2024-01-01",1,1,{}),("2024-05-01",1,2,{}),
                         ("2024-05-01",6,3,{}),("2024-10-01",1,4,{})]),sc)
    validate_windows(f,sc)
    fold=Fold(**_config("monthly_config")["date_policy"]["validation"])
    train,out,meta=split_fold(f,sc,fold,"horizon")
    assert train.label.tolist()==[1] and out.label.tolist()==[3,4]
    assert out.iloc[0].target_start==pd.Timestamp("2024-10-01")
    assert meta["fit_cutoff"]=="2024-05-01" and meta["late_targets_filtered"]==1
    with pytest.raises(ValueError,match="ileri"):
        split_fold(f,sc,replace(fold,cutoff="2024-10-01"),"horizon")


def test_monthly_extra_complete_calendar_window():
    sc=schema("monthly","regression",monthly_origin_policy="include_origin_month_on_first_day")
    f=validate(table(sc,[("2025-04-01",6,1,{}),("2024-10-01",1,2,{})]),sc)
    lo,hi=expected_windows(f,sc,full=True)
    assert (lo.ge("2024-10-01") & hi.le("2025-09-30")).tolist()==[True,True]
    narrow=(lo.ge("2025-04-01") & hi.le("2025-09-30"))
    assert narrow.tolist()==[True,False]


def test_monthly_test_refit_cannot_use_late_validation_targets():
    sc=schema("monthly","regression",monthly_origin_policy="include_origin_month_on_first_day")
    f=validate(table(sc,[("2025-04-01",1,1,{}),("2025-05-01",1,2,{}),
                         ("2025-05-01",6,3,{})]),sc)
    fold=Fold(**_config("monthly_config")["date_policy"]["final_test"])
    train,_,meta=split_fold(f,sc,fold,"horizon")
    assert train.label.tolist()==[1] and meta["late_targets_filtered"]==1 and meta["fit_cutoff"]=="2025-05-01"
    assert application_training_rows(f,sc,"2025-05-01","horizon").label.tolist()==[1]


@pytest.mark.parametrize("system",["daily","weekly"])
def test_classification_four_day_minimum(system):
    cols={"target_days":"td","reference_days":"rd"}
    if system=="weekly":
        cols["full_group"]="full"
    sc=schema(system,"classification",cols)
    def records(days,reference):
        horizons=[None] if system=="daily" else range(1,5)
        common={"full":days>=4 and reference>=4} if system=="weekly" else {}
        return table(sc,[("2024-01-01",h,1 if days>=4 and reference>=4 else np.nan,
                          {"td":days,"rd":reference,**common}) for h in horizons])
    assert effective_observations(validate(records(4,4),sc),sc).all()
    assert not effective_observations(validate(records(3,4),sc),sc).any()
    assert not effective_observations(validate(records(4,3),sc),sc).any()
    with pytest.raises(ValueError,match="Yetersiz"):
        validate(records(4,3).assign(label=1),sc)


def test_weekly_full_group_mask_must_match_horizons():
    sc=schema("weekly","classification",{"target_days":"td","reference_days":"rd","full_group":"full"})
    f=table(sc,[("2024-01-01",h,np.nan,{"td":3 if h==4 else 4,"rd":4,"full":True}) for h in range(1,5)])
    with pytest.raises(ValueError,match="horizon"):
        validate(f,sc)
    assert not effective_observations(validate(f.assign(full=False),sc),sc).any()


@pytest.mark.parametrize("month,days,sections,expected",[
    ("2024-01-15",11,3,False),("2024-01-15",12,3,True),
    ("2024-02-15",12,3,False),("2024-02-15",13,3,True),("2024-02-15",13,2,False),
])
def test_monthly_rounded_calendar_and_sections(month,days,sections,expected):
    sc=schema("monthly","regression",{"target_days":"td","target_sections":"ts"})
    f=validate(table(sc,[(month,1,1,{"td":days,"ts":sections})]),sc)
    assert bool(effective_observations(f,sc).iloc[0])==expected


def test_monthly_reference_and_effective_nan():
    sc=schema("monthly","classification",{"target_days":"td","target_sections":"ts","reference_days":"rd",
                                           "reference_sections":"rs","reference_month":"ref"})
    f=table(sc,[("2024-03-01",1,np.nan,{"td":12,"ts":3,"rd":12,"rs":2,"ref":"2024-02-01"})])
    assert not effective_observations(validate(f,sc),sc).any()
    with pytest.raises(ValueError,match="Yetersiz"):
        validate(f.assign(label=2),sc)
    with pytest.raises(ValueError,match="NaN"):
        require_aligned(f[["lag"]],f.label)


def test_membership_alignment_missing_feature_and_target_masks():
    sc=schema("daily","regression",{"observed":"mask"},membership_columns={"v":"partition_v"})
    f=table(sc,[("2024-01-01",1,1,{"mask":True,"partition_v":"train"}),
                ("2024-01-31",1,2,{"mask":True,"partition_v":"train"})])
    with pytest.raises(ValueError,match="üyeliğiyle"):
        split_fold(validate(f,sc),sc,Fold("v","2024-01-01","2024-01-31","2024-02-01","2024-02-29"),"full")
    with pytest.raises(ValueError,match="eksik sütunlar"):
        validate(f.drop(columns="lag"),sc)
    with pytest.raises(ValueError,match="İzin"):
        select_features(f,replace(sc,numeric=(*sc.numeric,"mask")))
    with pytest.raises(ValueError,match="uyuşmuyor"):
        require_aligned(f[["lag"]],f.label.iloc[::-1])


def test_common_hash_mismatch_and_unapproved_contract():
    check_source_hashes("a"*64,"A"*64)
    with pytest.raises(ValueError,match="uyuşmazlığı"):
        check_source_hashes("a"*64,"b"*64)
    with pytest.raises(PermissionError,match="onay"):
        validate_contract({"status":"pending_delivery"},schema("daily","regression"),"a"*64)


def test_inclusive_class_thresholds_and_baseline_coverage():
    assert [direction("100",v,"0.05") for v in ("95","105","105.0001")]==[1,1,2]
    dates=pd.date_range("2023-03-02",periods=7)
    history=pd.DataFrame({"date":dates,"available_at":dates+DAY,"price":np.arange(1,8)})
    assert regression_reference(history,"2024-02-27","seasonal_week",target_start="2024-02-29",
                                 target_end="2024-03-06",min_observations=4)==4.0
    f=pd.DataFrame(dict(series_id=["x","x"],actual=[1,2],prediction=[2,2],baseline=[1,np.nan]))
    result=shared_comparison(f,"baseline")
    assert result["model"]["n"]==result["baseline"]["n"]==1
    assert result["baseline_coverage"]==.5


def test_uncertainty_cannot_calibrate_on_test_or_in_sample():
    f=pd.DataFrame(dict(horizon=[1]*3,actual=[0,1,2],prediction=[1]*3,
                        partition=["validation","out_of_fold","test"],out_of_sample=[True]*3))
    with pytest.raises(ValueError,match="kalibrasyon|Kalibrasyon"):
        calibrate_monthly(f,min_samples=2)
    with pytest.raises(ValueError,match="Kalibrasyon"):
        calibrate_monthly(f.iloc[:2].assign(out_of_sample=False),min_samples=2)


def test_uncertainty_requires_samples_and_retains_interval_direction():
    f=pd.DataFrame(dict(horizon=[1,1,2],actual=[9,12,12],prediction=[10,10,10],
                        partition=["validation"]*3,out_of_sample=[True]*3))
    fitted=calibrate_monthly(f,min_samples=2)
    result=apply_monthly_intervals(pd.DataFrame({"horizon":[1,2],"prediction":[10,10]}),fitted)
    assert result.lower.iloc[0]==pytest.approx(9.15) and result.upper.iloc[0]==pytest.approx(11.85)
    assert np.isnan(result.lower.iloc[1]) and result.status.iloc[1]=="insufficient_samples"
    assert interval_metrics([10,10],result.lower,result.upper)["coverage"]==1


def test_plan_and_lock():
    cfg={name:_config(f"{name}_config") for name in ("daily","weekly","monthly")}
    assert sum(row["planned_fits"] for row in execution_plan(cfg))==162
    assert sum(row["planned_fits"] for row in execution_plan(cfg,include_conditional=True))==324
    cfg["monthly"]["enabled"]=False
    assert sum(row["planned_fits"] for row in execution_plan(cfg))==108
    assert all(value is False for value in _config("training_config")["real_training"].values())
    sc=schema("daily","regression")
    request=dict(mode="real",algorithm="linear",target_type="minimum",schema=vars(sc),
                 user_started_real_training=True,manual_refit_requested=True)
    with pytest.raises(PermissionError,match="kapalı"):
        run_training(request)
    with pytest.raises(PermissionError,match="kapalı"):
        refit_application(request)


def test_daily_weekly_difference_compares_only_h1_and_optionally_masks():
    from common.evaluation.metrics import daily_weekly_h1_difference

    daily=pd.DataFrame(dict(series_id=["x"]*7,forecast_origin=["t"]*7,horizon=range(1,8),
                            prediction=[10,30,10,10,10,10,10],
                            actual=[10,30,10,10,10,10,10],observed=[True,False,True,True,True,True,True]))
    weekly=pd.DataFrame(dict(series_id=["x"]*2,forecast_origin=["t"]*2,horizon=[1,2],prediction=[11,999]))
    assert daily_weekly_h1_difference(daily,weekly).difference.iloc[0]==pytest.approx(90/7-11)
    assert daily_weekly_h1_difference(daily,weekly,observed="observed").difference.iloc[0]==-1
