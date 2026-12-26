from datetime import datetime,timezone
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse
from threadpoolctl import threadpool_limits

from common.data.dataset import DatasetSchema
from common.evaluation.prediction_contract import validate_predictions
from common.evaluation.uncertainty import calibrate_monthly
from common.preprocessing.pipeline_factory import build_preprocessing_pipeline
from common.splitting.temporal import DAY
from common.training.checkpoints import Journal,identity,progress,serial_lock
from common.training.cli import TASK_ORDER,admission,task_records
from common.training.early_stopping import choose_iterations,inner_split
from common.training.hyperparameters import profiles,settings
from common.training.model_registry import REGISTRY,create_model
from common.training.selection import available_predictions,common_scope,proposed_price_correction,rank_candidates
from common.utils.training_resources import check_budget,gpu_memory


def matrix(task):
    i=np.arange(150)
    X=pd.DataFrame(dict(lag=np.where(i%11==0,np.nan,i%20),series_id=pd.Series([f"{j%12:03}" for j in i],dtype="string")))
    return X, pd.Series(i%3 if task=="classification" else (i%13)*1.5)


@pytest.mark.parametrize("task,name",[(t,m) for t,maps in REGISTRY.items() for m in maps])
def test_full_production_start_profile_fit(task,name,tmp_path):
    from sklearn.pipeline import Pipeline
    X,y=matrix(task)
    profile=settings(task,name,device="cpu")
    schema=DatasetSchema("daily",task,"label",("lag",),("series_id",))
    pp=build_preprocessing_pipeline(task,name,schema,profile["preprocessing"])
    model=create_model(task,name,profile["model_params"],device=profile["device"],
                       n_jobs=profile["n_jobs"],categorical=schema.categorical)
    pipe=Pipeline([("preprocessing",pp),("model",model)])
    with threadpool_limits(limits=profile["n_jobs"]):
        pipe.fit(X,y)
        pred=pipe.predict(X.iloc[:6])
        file=tmp_path/"pipeline.joblib"
        joblib.dump(pipe,file)
        np.testing.assert_allclose(joblib.load(file).predict(X.iloc[:6]),pred)
    assert np.isfinite(pred).all()
    if name in {"linear","logistic"}:
        assert issparse(pp.transform(X))
    if name=="xgboost":
        assert not issparse(pp.transform(X)) and np.isnan(pp.transform(X)[:,0]).any()
        assert (pp.transform(X)[:,0]==0).any()


@pytest.mark.parametrize("task,name",[(t,m) for t in REGISTRY for m in ("xgboost","catboost")])
def test_gpu_start_profiles(task,name):
    if not gpu_memory().get("vram_free_mib"):
        pytest.skip("GPU resources unavailable")
    X,y=matrix(task)
    profile=settings(task,name)
    sc=DatasetSchema("daily",task,"label",("lag",),("series_id",))
    X=build_preprocessing_pipeline(task,name,sc,profile["preprocessing"]).fit_transform(X)
    m=create_model(task,name,profile["model_params"],device=profile["device"],n_jobs=4,categorical=sc.categorical)
    with threadpool_limits(limits=4):
        m.fit(X,y)
        assert np.isfinite(m.predict(X[:4])).all()
    if name=="xgboost":
        assert json.loads(m.get_booster().save_config())["learner"]["generic_param"]["device"]=="cuda:0"
    else:
        assert m.get_params()["task_type"]=="GPU"


def test_profiles_tuning_and_device_separation():
    assert settings("classification","logistic")["model_params"]["l1_ratio"]==0
    assert settings("regression","xgboost")["device"]=="cuda:0"
    assert settings("regression","xgboost",device="cpu")["device"]=="cpu"
    assert "max_samples" not in settings("regression","extra_trees")["model_params"]
    assert settings("regression","random_forest",variant=3)["model_params"]["max_depth"]==20
    with pytest.raises(ValueError):
        settings("regression","linear",variant=1)
    with pytest.raises(ValueError):
        settings("regression","lightgbm",device="cuda:0")


def inner_data():
    origins=pd.date_range("2024-01-01",periods=125)
    return pd.DataFrame(dict(forecast_origin=origins,target_start=origins+DAY,target_end=origins+DAY,
                             target_available_at=origins+2*DAY,horizon=1,lag=np.arange(len(origins)),
                             label=np.sin(np.arange(len(origins))),series_id="001"))


@pytest.mark.parametrize("name",["xgboost","lightgbm","catboost"])
def test_real_backend_inner_early_stopping_synthetic(name):
    sc=DatasetSchema("daily","regression","label",("horizon","lag"),("series_id",))
    data=inner_data()
    outer_cutoff=data.target_available_at.max()
    split=inner_split(data,sc,"horizon",outer_cutoff)
    assert split.train.target_available_at.le(split.cutoff).all()
    assert split.validation.target_available_at.le(outer_cutoff).all()
    assert set(split.train.index).isdisjoint(split.validation.index)
    profile=settings("regression",name,device="cpu",pilot=True)
    def model():
        return create_model("regression",name,profile["model_params"],categorical=sc.categorical)
    best,meta=choose_iterations(name,split,sc,build_preprocessing_pipeline("regression",name,sc),model,5,500)
    assert 1<=best<=30 and meta["status"]=="tuned_on_inner_training"


def predictions(values,stage="validation"):
    return pd.DataFrame(dict(fold="v",series_id=["01","02"],forecast_origin=["2024-05-01"]*2,
                             horizon=[6,6],actual=[10.,20.],prediction=values,
                             target_available_at=["2025-05-01","2025-05-02"],evaluation=stage))


def test_monthly_selection_filters_before_first_origin_and_pairs():
    a,b=predictions([10,0]),predictions([12,20])
    summaries=common_scope({"a":a,"b":b},"regression","monthly","2025-05-01")
    assert summaries["a"]["n"]==1 and summaries["a"]["primary"]==0 and summaries["b"]["primary"]==2
    assert rank_candidates(summaries,"regression")==["a","b"]
    with pytest.raises(ValueError,match="Tarihsel"):
        available_predictions(a.assign(evaluation="final_test"),"2025-10-01")
    assert len(available_predictions(a.assign(evaluation="cv"),"2024-05-01"))==0


def test_interval_cutoff_and_counts():
    data=predictions([10,20]).assign(partition="validation",out_of_sample=True)
    calibration=calibrate_monthly(data,min_samples=2,cutoff="2025-05-01")
    row=calibration.loc[calibration.horizon.eq(6)].iloc[0]
    assert row.n==row.unique_series==row.unique_origins==1 and row.status=="insufficient_samples"


def prepare_attempt(attempt):
    attempt.mkdir()
    (attempt/"metadata.json").write_text('{"metrics":{"mae":1}}',encoding="utf-8")
    (attempt/"fold_result.json").write_text('{"run_id":"synthetic","verified":true}',encoding="utf-8")
    for file in ("predictions.csv","grouped_metrics.csv"):
        (attempt/file).write_text("id,val\n1,2\n",encoding="utf-8")


def test_resume_with_integrity_check_and_data_version(tmp_path):
    contract={"fold":"fold_1","algorithm":"linear","data_hash":"one"}
    registry=Journal(tmp_path,contract)
    first=registry.start()
    assert registry.completed() is None
    second=registry.start()
    assert first!=second and identity(contract)!=identity(dict(contract,data_hash="two"))
    prepare_attempt(second)
    registry.complete(second)
    assert Journal(tmp_path,contract).completed()==second
    (second/"metadata.json").write_text("{",encoding="utf-8")
    assert Journal(tmp_path,contract).completed() is None
    fail=Journal(tmp_path,dict(contract,algorithm="other"))
    fail.write("FAILED",error="synthetic")
    prog=progress(tmp_path,planned=2,started=datetime.now(timezone.utc))
    assert prog["FAILED"]==1 and "synthetic" in (tmp_path/"failed_runs.json").read_text(encoding="utf-8")


def test_resources_and_exclusive_execution(tmp_path):
    limits=profiles()["resources"]
    good=dict(ram_available_bytes=8*2**30,disk_free_bytes=12*2**30,vram_free_mib=1500)
    check_budget(good,limits,"cuda:0")
    with pytest.raises(RuntimeError,match="RAM"):
        check_budget(good,limits,"cpu",estimated_dense_bytes=5*2**30)
    with pytest.raises(RuntimeError,match="GPU"):
        check_budget(dict(good,vram_free_mib=100),limits,"cuda:0")
    with serial_lock(tmp_path):
        with pytest.raises(RuntimeError,match="oturumu"):
            with serial_lock(tmp_path):
                raise AssertionError("lock accepted second worker")


def test_parallel_task_permissions(monkeypatch):
    from common.training import cli
    task_settings={"training_enabled":True,"data_delivery_verified":True}
    state={"real_training":{"real_training_enabled":True,"strategy_approved":True,"data_delivery_verified":True},
           "task_permissions":{"regression":task_settings,"classification":{}}}
    monkeypatch.setattr(cli,"_config",lambda _:state)
    admission("regression",True)
    with pytest.raises(PermissionError):
        admission("classification",True)
    with pytest.raises(PermissionError):
        admission("regression",False)


def test_prediction_contracts_keep_raw_and_validate_class_order():
    base=dict(series_id="001",resolution="daily",forecast_origin="2026-01-01",
              target_start="2026-01-02",target_end="2026-01-02",horizon=1,model_version="synthetic")
    reg=dict(base,product_name="örnek",category="sebze",predicted_min=9,predicted_max=-1,predicted_midpoint=4,
             prediction_interval_lower=None,prediction_interval_upper=None,latest_data_date="2025-12-31")
    validated=validate_predictions(pd.DataFrame([reg]),"regression")
    assert validated.inverted.iloc[0] and validated.negative.iloc[0] and validated.predicted_max.iloc[0]==-1
    fixed=proposed_price_correction([9],[-1])
    assert fixed.corrected_min.iloc[0]==0 and fixed.corrected_max.iloc[0]==9
    cls=dict(base,target_end="2026-01-08",horizon=None,predicted_class=2,predicted_direction="Artış",
             probability_down=.1,probability_flat=.2,probability_up=.7,threshold=.03)
    assert validate_predictions(pd.DataFrame([cls]),"classification").series_id.iloc[0]=="001"
    with pytest.raises(ValueError,match="olasılık"):
        validate_predictions(pd.DataFrame([dict(cls,probability_up=.6)]),"classification")


def test_external_plan_uses_two_e0_finalists_and_blocks_alias(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from common.training import cli

    item=dict(resolution="daily",task="regression",target_type="minimum",cv_selection_cutoff="2024-05-01",
              groups={"E0":{},"E1":{},"E2":{},"E3":{},"E9":{}})
    entries={name:[({"algorithm":name,"variant":0,"experiment_group":"E0"},None,None)]
             for name in ("linear","random_forest","extra_trees")}
    scores={name:{"primary":i+1,"std":0} for i,name in enumerate(entries)}
    monkeypatch.setattr(cli,"result_files",lambda *args:entries)
    monkeypatch.setattr(cli,"scores_for",lambda *args,**kwargs:(scores,entries,{}))
    monkeypatch.setattr(cli,"_config",lambda _:{"tasks":{"regression":{"external_experiments":{
        "E1":{"status":"eligible"},"E2":{"status":"conditional"},"E3":{"status":"eligible"}}}}})
    args=SimpleNamespace(group=None,algorithm=None)
    options=cli.planned(item,"external",tmp_path,args)
    assert len(options)==4 and {row[1] for row in options}=={"linear","random_forest"}
    assert {row[0] for row in options}=={"E1","E3"}
    args.group="E9"
    with pytest.raises(ValueError,match="Kapalı"):
        cli.planned(item,"external",tmp_path,args)


def test_runner_synthetic_with_profile_and_inner_refit():
    from common.training.training_runner import run_training
    data=inner_data().assign(category="sentetik")
    sc=DatasetSchema("daily","regression","label",("horizon","lag"),("series_id",))
    config=dict(mode="test",schema=vars(sc),target_type="minimum",algorithm="lightgbm",
                evaluation="validation",window_policy="horizon",early_stopping=True,
                folds=[dict(name="validation",train_start="2024-01-02",train_end="2024-03-31",
                            eval_start="2024-04-01",eval_end="2024-05-07")],
                **settings("regression","lightgbm",pilot=True))
    result=run_training(config,data)
    assert result["artifacts_verified"] and result["folds"][0]["first_evaluation_origin"]=="2024-03-31"


def test_predicted_scope_requires_four_days_for_daily_macro_mae():
    from common.training.selection import primary_metrics
    rows=[dict(series_id=series,forecast_origin="2024-01-01",horizon=h,actual=1,prediction=prediction)
          for series,count,prediction in [("a",4,3),("b",3,100)] for h in range(1,count+1)]
    assert primary_metrics(pd.DataFrame(rows),"regression","daily")==2


def test_correction_report_preserves_raw_and_requires_frozen_test_policy():
    from common.training.selection import evaluate_price_pair
    f=pd.DataFrame(dict(evaluation=["validation"],series_id=["a"],actual_min=[0.],actual_max=[9.],
                        predicted_min=[9.],predicted_max=[-1.]))
    values,scores=evaluate_price_pair(f)
    assert values.predicted_max.iloc[0]==-1 and scores["max"]["corrected"]["mae"]==0
    with pytest.raises(ValueError,match="sabitlenmeli"):
        evaluate_price_pair(f.assign(evaluation="final_test"))


def test_cli_dry_run_does_not_open_training_or_create_output(tmp_path):
    from types import SimpleNamespace
    from common.training.cli import execute
    args=SimpleNamespace(task="regression",resolution="daily",target="minimum",stage="all",
                         algorithm=None,group=None,fold=None,execute=False,output=tmp_path/"absent")
    item=dict(resolution="daily",task="regression",target_type="minimum",groups={})
    execute({"tasks":[item]},args)
    assert not args.output.exists()


def test_verify_and_publish_actual_serialized_pipeline(tmp_path):
    from sklearn.pipeline import Pipeline
    from common.data.dataset import load_dataset,select_features
    from common.training.artifacts import digest
    from common.training.cli import verify_model
    from common.training.training_runner import _config

    raw=inner_data().iloc[:12].assign(category="test")
    sc=DatasetSchema("daily","regression","label",("horizon","lag"),("series_id","category"))
    data_path=tmp_path/"sample.csv"
    raw.to_csv(data_path,index=False)
    data=load_dataset(data_path,sc)
    X=select_features(data,sc)
    pipe=Pipeline([("preprocessing",build_preprocessing_pipeline("regression","linear",sc)),
                   ("model",create_model("regression","linear"))]).fit(X,data.label)
    registry=Journal(tmp_path/"results",{"stage":"test","synthetic":True})
    attempt=registry.start()
    prepare_attempt(attempt)
    metadata={"schema":vars(sc),"source_sha256":digest(data_path),"metrics":{"mae":0}}
    (attempt/"metadata.json").write_text(json.dumps(metadata),encoding="utf-8")
    joblib.dump(pipe,attempt/"pipeline.joblib")
    data[list(sc.primary_key)].assign(category="test",prediction=pipe.predict(X)).to_csv(attempt/"predictions.csv",index=False)
    registry.complete(attempt)
    result=verify_model(registry.folder.parent,registry.key,data_path,tmp_path/"models")
    assert result["predictions_verified"]==12
    assert (tmp_path/"models"/registry.key/"pipeline.joblib").is_file()
