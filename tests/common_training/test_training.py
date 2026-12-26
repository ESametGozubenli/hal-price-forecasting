from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

from common.data.dataset import DatasetSchema,load_dataset,select_features,validate
from common.evaluation.baselines import regression_reference,fit_majority
from common.evaluation.metrics import (classification_metrics,direction,direction_agreement,fold_summary,
    grouped_metrics,matched_weekly,price_outputs,regression_metrics,resolution_difference,shared_comparison)
from common.preprocessing.pipeline_factory import build_preprocessing_pipeline,validate_training_features
from common.splitting.temporal import Fold,expanding_folds,split_fold,target_window,validate_windows
from common.training.model_registry import create_model
from common.training.training_runner import run_training


def fixture(resolution="daily",task="regression"):
    origins = {
        "daily":("2024-01-10","2024-01-20","2024-01-31","2024-02-15"),
        "weekly":("2024-01-01","2024-01-20","2024-01-31","2024-02-15"),
        "monthly":("2024-01-15","2024-02-15","2024-03-15","2024-05-20"),
    }[resolution]
    limit = {"daily":7,"weekly":4,"monthly":6}[resolution]
    classification_daily = task=="classification" and resolution=="daily"
    hs = (None,) if classification_daily else (1,limit)
    numeric = ("lag_price",) if classification_daily else ("horizon","lag_price")
    schema = DatasetSchema(resolution,task,"label",numeric,("series_id","category"),metadata=("observed",))
    records = []
    for phase,origin in enumerate(origins):
        for i in range(9):
            for h in hs:
                start,end = target_window(origin,resolution,h,task)
                item = dict(series_id=f"{i+1:03}",category="İthal" if phase==3 else ("Meyve" if i%2 else "Sebze"),
                            forecast_origin=origin,target_start=start,target_end=end,
                            target_available_at=end+pd.Timedelta(np.timedelta64(1,"D")),
                            label=(i%3 if task=="classification" else (i+phase+1)*2.5),
                            lag_price=(np.nan if i==0 else i+phase),observed=(i!=0))
                if h is not None:
                    item["horizon"] = h
                records.append(item)
    if resolution=="monthly":
        fold = Fold("f","2024-02-01","2024-08-31","2024-09-01","2024-12-31",cutoff="2024-03-15")
        # The first September target is forecast on March 15, six months ahead.
        policy = "horizon"
    else:
        fold = Fold("f","2024-01-01","2024-01-31","2024-02-01","2024-03-31")
        policy = "full" if resolution=="daily" else "horizon"
    return pd.DataFrame(records),schema,fold,policy


@pytest.mark.parametrize("file_type",["csv","parquet"])
def test_reader_preserves_identity_and_missingness(tmp_path,file_type):
    frame,schema,_,_ = fixture()
    path = tmp_path/f"mini.{file_type}"
    if file_type=="csv":
        frame.to_csv(path,index=False,encoding="utf-8-sig")
    else:
        frame.to_parquet(path,index=False)
    actual = load_dataset(path,schema)
    assert actual.series_id.iloc[0]=="001" and "İthal" in actual.category.unique()
    assert actual.lag_price.isna().any()
    assert list(select_features(actual,schema))==list(schema.features)


@pytest.mark.parametrize("problem",["missing","duplicate","bad_type","invalid_horizon","infinity","bad_date"])
def test_schema_rejects_bad_input(problem):
    f,s,_,_ = fixture()
    if problem=="missing":
        f = f.drop(columns="label")
    elif problem=="duplicate":
        f = pd.concat([f,f.iloc[:1]],ignore_index=True)
    elif problem=="bad_type":
        f["lag_price"] = "metin"
    elif problem=="invalid_horizon":
        f.loc[0,"horizon"] = 8
    elif problem=="infinity":
        f.loc[0,"lag_price"] = np.inf
    else:
        f.loc[0,"forecast_origin"] = "2024-02-30"
    with pytest.raises(ValueError):
        validate(f,s)


@pytest.mark.parametrize("blocked",["label","future_count","observed_horizon_mask","split","fold_id","target_end"])
def test_allowlist_rejects_leakage(blocked):
    _,s,_,_ = fixture()
    with pytest.raises(ValueError,match="İzin"):
        replace(s,numeric=(*s.numeric,blocked)).check()


def test_known_calendar_and_external_asof():
    f,s,_,_ = fixture()
    f["target_month"] = f.target_start.dt.month
    f["usd_lag"] = 10.0
    f["usd_date"] = f.forecast_origin
    s = replace(s,numeric=(*s.numeric,"target_month","usd_lag"),
                calendar={"target_month":"month"},external={"usd_lag":"usd_date"})
    validate_windows(validate(f,s),s)
    f.loc[0,"usd_date"] = "2025-11-01"
    with pytest.raises(ValueError,match="erişilemeyen"):
        validate(f,s)


@pytest.mark.parametrize("resolution,task,h,origin,expected",[
    ("daily","regression",7,"2024-02-24",("2024-03-02","2024-03-02")),
    ("daily","classification",None,"2024-02-24",("2024-02-25","2024-03-02")),
    ("weekly","classification",4,"2024-02-01",("2024-02-23","2024-02-29")),
    ("monthly","classification",2,"2023-12-16",("2024-02-01","2024-02-29")),
    ("monthly","regression",1,"2024-01-16",("2024-02-01","2024-02-29")),
    ("monthly","regression",1,"2023-01-16",("2023-02-01","2023-02-28")),
])
def test_calendar_windows(resolution,task,h,origin,expected):
    assert target_window(origin,resolution,h,task)==tuple(map(pd.Timestamp,expected))


def test_full_window_and_late_labels():
    f,s,fold,_ = fixture()
    f = validate(f,s)
    full,dev,_ = split_fold(f,s,fold,"full")
    horizon,_,details = split_fold(f,s,fold,"horizon")
    assert len(horizon)>=len(full) and details["late_targets_filtered"]==0
    t = Fold("wait","2024-01-01","2024-02-01","2024-02-02","2024-03-31",cutoff="2024-01-20")
    train,_,details = split_fold(f,s,t,"horizon")
    assert details["late_targets_filtered"]>0 and train.target_available_at.le("2024-01-20").all()
    with pytest.raises(ValueError,match="ileri"):
        split_fold(f,s,replace(t,cutoff="2024-03-01"),"horizon")
    f.loc[0,"target_available_at"] = f.loc[0,"target_end"]
    with pytest.raises(ValueError,match=r"\+1"):
        split_fold(f,s,fold,"full")
    assert dev.target_start.ge("2024-02-01").all()


def test_expanding_window():
    raw=[dict(name=f"f{k}",train_start="2019-01-01",train_end=f"{k}-12-31",
              eval_start=f"{k+1}-01-01",eval_end=f"{k+1}-12-31") for k in (2020,2021,2022)]
    assert len(expanding_folds(raw))==3
    raw[1]["train_start"]="2019-02-01"
    with pytest.raises(ValueError,match="genişleyen"):
        expanding_folds(raw)


def test_preprocessing_uses_only_training_and_rejects_empty():
    f,s,fold,_ = fixture(task="classification")
    train,evaluation,_ = split_fold(validate(f,s),s,fold,"full")
    X = select_features(train,s)
    validate_training_features(X)
    prep = build_preprocessing_pipeline("classification","logistic",s,{"sparse":False})
    prep.fit(X)
    num = prep.named_transformers_["numeric"]
    enc = prep.named_transformers_["categorical"].named_steps["encoder"]
    assert num.named_steps["imputer"].statistics_[0] == pytest.approx(X.lag_price.median())
    filled = num.named_steps["imputer"].transform(X[["lag_price"]])
    np.testing.assert_allclose(num.named_steps["scaler"].mean_,filled.mean(axis=0))
    assert "v:İthal" not in enc.categories_[1]
    assert prep.transform(select_features(evaluation,s)).shape[1]==prep.transform(X).shape[1]
    with pytest.raises(ValueError,match="tümü eksik"):
        validate_training_features(X.assign(lag_price=np.nan))


def test_regression_metrics_and_groups():
    m=regression_metrics([1,2,3,4],[2,4,3,0],["A","A","A","B"])
    assert m["mae"]==m["micro_mae"]==1.75
    assert m["macro_mae"]==2.5 and m["rmse"]==pytest.approx(np.sqrt(5.25))
    assert m["r2"]==pytest.approx(-3.2)
    assert np.isnan(regression_metrics([1,1],[1,2])["r2"])
    assert regression_metrics([np.nan,2],[0,3],mask=[True,False])["n"]==0
    f=pd.DataFrame(dict(actual=[1,2,3],prediction=[2,4,3],series_id=["A","A","B"],horizon=[1,1,2]))
    result=grouped_metrics(f,["horizon","series_id"],"regression")
    assert [row["mae"] for row in result]==[1.5,0,1.5,0]
    assert fold_summary([m,m],["mae"])["mae"]=={"mean":1.75,"std":0.0,"n":2}


def test_classification_metrics_and_decimal_threshold():
    m=classification_metrics([0,0,1,2],[0,1,1,2])
    assert m["accuracy"]==.75 and m["macro_f1"]==pytest.approx(7/9)
    assert m["confusion_matrix"]==[[1,1,0],[0,1,0],[0,0,1]]
    assert classification_metrics([1],[1])["absent_classes"]==[0,2]
    assert np.isnan(classification_metrics([np.nan],[1])["macro_f1"])
    assert direction("100","103","0.03")==direction("100","97","0.03")==1
    assert direction("100","103.0001","0.03")==2 and direction("100","96.9999","0.03")==0
    assert direction_agreement([0,1,2],[0,2,2])["agreement"]==pytest.approx(2/3)


def test_aggregation_baseline_and_raw_outputs():
    f=pd.DataFrame(dict(series_id=["A"]*3,forecast_origin=["t"]*3,horizon=[1,2,3],
                        actual=[10,np.nan,30],prediction=[20,1000,20],observed_horizon_mask=[True,False,True],
                        naive=[11,500,np.nan]))
    weekly=matched_weekly(f)
    assert weekly.actual.iloc[0]==weekly.prediction.iloc[0]==20
    assert shared_comparison(f,"naive")["model"]["n"]==1
    direct=weekly.assign(prediction=24)
    assert resolution_difference(weekly,direct,["series_id","forecast_origin"]).difference.iloc[0]==-4
    raw=price_outputs([2,-1],[1,5])
    assert raw.inverted.tolist()==[True,False] and raw.negative.tolist()==[False,True]
    assert raw.predicted_min.tolist()==[2,-1]


def test_baseline_uses_available_history():
    dates=pd.date_range("2024-01-01","2024-01-08")
    f=pd.DataFrame(dict(date=dates,available_at=dates+pd.Timedelta(np.timedelta64(1,"D")),price=np.arange(1,9)))
    assert regression_reference(f,"2024-01-08","last_known")==7
    assert regression_reference(f,"2024-01-08","last_7_mean",min_observations=7)==4
    assert regression_reference(f,"2024-01-08","last_week_same_day",target_start="2024-01-09")==2
    assert np.isnan(regression_reference(f,"2024-01-08","last_complete_month",min_observations=1))
    assert fit_majority([0,2,2]).predict([[0]])[0]==2


PARAMETERS = {
    "linear":{},"logistic":{"max_iter":100},"random_forest":{"n_estimators":3,"max_depth":2},
    "extra_trees":{"n_estimators":3,"max_depth":2},"xgboost":{"n_estimators":3,"max_depth":2},
    "lightgbm":{"n_estimators":3,"max_depth":2,"min_child_samples":2},
    "catboost":{"iterations":3,"depth":2},
}


def run_config(schema,fold,policy,algorithm):
    return dict(mode="test",schema=vars(schema),folds=[vars(fold)],window_policy=policy,
                algorithm=algorithm,target_type="direction" if schema.task=="classification" else "minimum",
                model_params=PARAMETERS[algorithm],n_jobs=1,
                native_export=algorithm in {"catboost","xgboost","lightgbm"})


@pytest.mark.parametrize("task,algorithm",[(task,name) for task,linear in
    [("regression","linear"),("classification","logistic")] for name in
    [linear,"random_forest","extra_trees","xgboost","lightgbm","catboost"]])
def test_native_model_smoke(task,algorithm):
    data,schema,fold,policy=fixture(task=task)
    result=run_training(run_config(schema,fold,policy,algorithm),data)
    assert result["artifacts_verified"] and result["folds"][0]["fold"]=="f"
    assert np.isfinite(result["folds"][0]["mae" if task=="regression" else "macro_f1"])


@pytest.mark.parametrize("resolution,task",[(r,t) for r in ("weekly","monthly") for t in ("regression","classification")])
def test_other_resolutions(resolution,task):
    f,s,fold,policy=fixture(resolution,task)
    result=run_training(run_config(s,fold,policy,"linear" if task=="regression" else "logistic"),f)
    assert result["artifacts_verified"]


def test_missing_class_xgboost_alignment():
    f,s,fold,policy=fixture(task="classification")
    f.loc[(f.forecast_origin<"2024-02-01") & f.label.eq(1),"label"]=2
    result=run_training(run_config(s,fold,policy,"xgboost"),f)
    assert result["artifacts_verified"]


def test_real_lock_and_test_output_isolation(tmp_path):
    f,s,fold,policy=fixture()
    config=run_config(s,fold,policy,"linear")
    for flags in ({},{ "user_started_real_training":True, "strategy_approved":True,"data_delivery_verified":True}):
        with pytest.raises(PermissionError,match="kapalı"):
            run_training(dict(config,mode="real",data_path=tmp_path/"missing.csv",**flags))
    with pytest.raises(PermissionError,match="geçici"):
        run_training(dict(config,output_dir=tmp_path/"must_not_exist"),f)
    with pytest.raises(PermissionError,match="E0"):
        run_training(dict(config,experiment_group="E4"),f)
    assert not (tmp_path/"must_not_exist").exists()
    with pytest.raises(ValueError,match="tohum"):
        create_model("regression","linear",random_state=-1)


def test_full_monthly_and_weekly_boundary():
    assert target_window("2023-12-31","monthly",full=True) == (
        pd.Timestamp("2024-01-01"),pd.Timestamp("2024-06-30"))
    f,s,fold,_ = fixture("weekly")
    f = validate(f,s)
    _,partial,_ = split_fold(f,s,fold,"horizon")
    train,complete,_ = split_fold(f,s,fold,"full")
    assert len(complete)<len(partial)
    assert train.forecast_origin.eq("2024-01-01").all()
    assert partial.forecast_origin.eq("2024-01-20").any() and not complete.forecast_origin.eq("2024-01-20").any()


def test_model_configuration_checks():
    with pytest.raises(ValueError,match="Bilinmeyen"):
        create_model("regression","xgboost",{"invented_parameter":4})
    with pytest.raises(ValueError,match="altyapı"):
        create_model("regression","xgboost",{"device":"cuda"})


def test_release_gate_steps(monkeypatch):
    from common.training import training_runner as runner

    _,schema,_,_=fixture()
    approved = dict(real_training_enabled=True,data_delivery_verified=True,strategy_approved=True)
    task = dict(status="pending_delivery",window_policy="full",dataset_sha256="example",
                feature_allowlist=list(schema.features),numeric_features=list(schema.numeric),
                categorical_features=list(schema.categorical),external_experiments={
                    "E0":{"status":"eligible","feature_availability":{}}, "E4":{"status":"disabled"}})
    schema = replace(schema, observation_columns={"observed":"observed"}, membership_columns={"f":"membership"})
    source_hash = "a"*64
    task["data_contract"] = dict(status="approved",version="test", common_source_sha256=source_hash,
        counterpart_source_sha256=source_hash,hal_source_sha256=source_hash,eligibility_columns=schema.observation_columns,
        membership_columns=schema.membership_columns)
    state = {"project_scope":{"source":{"sha256":source_hash}}, "training_config":{"real_training":approved,"task_permissions":{"regression":{"training_enabled":True,"data_delivery_verified":True}}},
             "daily_config":{"tasks":{"regression":task},"date_policy":{"status":"approved"}}}
    monkeypatch.setattr(runner,"_config",state.__getitem__)
    request = dict(user_started_real_training=True,window_policy="full")
    with pytest.raises(PermissionError,match="şeması"):
        runner._approve(request,schema)
    task["status"] = "approved"
    with pytest.raises(PermissionError,match="Dış etken"):
        runner._approve(dict(request,experiment_group="E4"),schema)
    task["feature_allowlist"] = None
    with pytest.raises(PermissionError,match="özellik şeması"):
        runner._approve(request,schema)
    task["feature_allowlist"] = list(schema.features)
    with pytest.raises(PermissionError,match="sabitlenmeli"):
        runner._approve(dict(request,evaluation="final_test"),schema)
    assert runner._approve(request,schema)[1] is task


def test_seasonal_baseline_and_future_release():
    f=pd.DataFrame(dict(date=pd.to_datetime(["2023-02-01","2023-02-28","2024-01-31"]),
                        available_at=pd.to_datetime(["2023-02-02","2023-03-01","2024-02-01"]),
                        price=[2.0,4.0,9.0]))
    assert regression_reference(f,"2024-02-01","last_complete_month",min_observations=1)==9.0
    assert regression_reference(f,"2024-01-31","seasonal_month",target_start="2024-02-01",min_observations=2)==3.0
    f.loc[1,"available_at"] = pd.Timestamp("2024-02-01")
    assert np.isnan(regression_reference(f,"2024-01-31","seasonal_month",target_start="2024-02-01",min_observations=1))
