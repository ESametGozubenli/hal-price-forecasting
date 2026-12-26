"""Run chronologically isolated folds, with real-data training locked by default."""
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import gc
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common.data.regression_acceptance import guard_training_request,require_scoped_approval
from common.data.contracts import require_aligned,validate_contract
from common.data.eligibility import effective_observations
from common.data.dataset import DatasetSchema,load_dataset,select_features,validate
from common.evaluation.baselines import fit_majority
from common.evaluation.metrics import (CLASSES,CLASS_NAMES,classification_metrics,fold_summary,
                                       grouped_metrics,matched_weekly,regression_metrics,shared_comparison)
from common.preprocessing.pipeline_factory import EncodedClasses,build_preprocessing_pipeline,validate_training_features
from common.splitting.temporal import Fold,day,expected_windows,expanding_folds,split_fold,validate_windows
from common.training.artifacts import create_run,digest,save_artifact,write_json
from common.training.model_registry import REGISTRY,create_model
from common.training.checkpoints import serial_lock
from common.training.early_stopping import ITERATIONS,choose_iterations,inner_split
from common.training.hyperparameters import profiles
from common.utils.training_resources import snapshot,check_budget,monitor
from common.utils.resources import process_usage,versions
from sklearn.pipeline import Pipeline


PROJECT = Path(__file__).resolve().parents[2]


def _config(name):
    return json.loads((PROJECT/"configs"/f"{name}.json").read_text(encoding="utf-8-sig"))


def _approve(config,schema):
    guard_training_request(config)
    state = _config("training_config")
    scope=config.get("approval_scope")
    if scope:
        selected=require_scoped_approval(scope,schema.task,config.get("execution_stage"),
                                         config.get("user_started_real_training"))
        stage=config["execution_stage"]
        approved_evaluation={"pilot":"cv","e0":"cv","validation":"validation","test":"final_test","deployment":"final_test"}
        if (config.get("experiment_group","E0")!="E0" or config.get("evaluation","cv")!=approved_evaluation.get(stage)
                or bool(config.get("manual_refit_requested"))!=(stage=="deployment") or config.get("data_version")!="burak-17.1"
                or config.get("dataset_sha256")!=selected["datasets"].get(schema.resolution)):
            raise PermissionError("Veri veya işlem Burak 17.1 onay kapsamına girmiyor")
    approval = state["real_training"]
    required = ("real_training_enabled","data_delivery_verified","strategy_approved")
    if not scope and (not all(approval.get(flag) is True for flag in required) or config.get("user_started_real_training") is not True):
        raise PermissionError("Gerçek eğitim kapalı. Veri, strateji ve kullanıcı başlangıç onayı gerekli.")
    permission=state.get("task_permissions",{}).get(schema.task,{})
    if not scope and not (permission.get("training_enabled") is True and permission.get("data_delivery_verified") is True):
        raise PermissionError("Görev türü için bağımsız teslim ve eğitim izni gerekli")
    resolution = _config(f"{schema.resolution}_config")
    task_config = resolution["tasks"][schema.task]
    if task_config["status"] != "approved" or resolution["date_policy"]["status"] != "approved":
        raise PermissionError("Görev şeması ve tarih politikası onaylanmalı")
    if task_config.get("window_policy") not in {"full","horizon"} or config.get("window_policy") != task_config["window_policy"]:
        raise PermissionError("Hedef pencere politikası onayı gerekli")
    group = task_config["external_experiments"].get(config.get("experiment_group","E0"),{})
    feature_contract=group if group.get("feature_allowlist") is not None else task_config
    if (list(schema.features) != feature_contract.get("feature_allowlist") or
            list(schema.numeric) != feature_contract.get("numeric_features") or
            list(schema.categorical) != feature_contract.get("categorical_features")):
        raise PermissionError("Onaylı ve sıralı özellik şeması gerekli")
    if group.get("status")!="eligible":
        raise PermissionError("Dış etken grubu onaylanmadı veya yinelenen deney")
    if schema.external != group.get("feature_availability",{}) or (
            schema.external and not group.get("source_version")):
        raise PermissionError("Dış etken sütunları, kaynak sürümü ve erişim şeması eşleşmeli")
    if not task_config.get("dataset_sha256"):
        raise PermissionError("Teslim SHA-256 kaydı gerekli")
    if config.get("evaluation","cv") == "final_test" and not (
            config.get("selection_frozen") is True and (scope or task_config.get("final_selection_approved") is True)):
        raise PermissionError("Kronolojik test için seçim kaydı sabitlenmeli")
    if config.get("evaluation")=="final_test":
        path=config.get("selection_path")
        expected=(selected.get("selection_hashes",{}).get(f"{schema.resolution}:{config.get('target_type')}")
                  if scope else task_config.get("final_selection_sha256"))
        if not path or not expected or digest(path)!=expected or config.get("selection_sha256")!=expected:
            raise PermissionError("Onaylı dondurulmuş seçim SHA-256 kaydı gerekli")
        selected=json.loads(Path(path).read_text(encoding="utf-8"))
        fields={"algorithm":config["algorithm"],"group":config.get("experiment_group","E0"),
                "threshold":config.get("threshold"),"version":config.get("parameter_version"),
                "device":config.get("device","cpu"),"model_params":config.get("model_params"),"n_jobs":config.get("n_jobs"),
                "data_hash":config.get("dataset_sha256"),"fixed_iterations":config.get("fixed_iterations")}
        if any(selected.get(key)!=value for key,value in fields.items()) or selected["feature_order"]!=list(schema.features):
            raise PermissionError("Seçim kanıtı model yapılandırmasıyla uyuşmuyor")
    validate_contract(task_config.get('data_contract'),schema,_config('project_scope')['source']['sha256'])
    return resolution,task_config


def _folds(config,resolution):
    mode = config.get("evaluation","cv")
    if mode not in {"cv","validation","final_test"}:
        raise ValueError("Geçersiz değerlendirme modu")
    if resolution is None:
        definitions = config["folds"]
    else:
        policy = resolution["date_policy"]
        definitions = policy["folds"] if mode=="cv" else [policy[mode]]
        if mode=="cv" and len(definitions)!=3:
            raise ValueError("Onaylı üç genişleyen fold gerekli")
    if mode=="cv":
        return expanding_folds(definitions)
    if len(definitions)!=1:
        raise ValueError("Tek kronolojik doğrulama veya test kesimi gerekli")
    fold = Fold(**definitions[0])
    fold.dates()
    return [fold]


def _probabilities(pipeline,X,output):
    probability = np.asarray(pipeline.predict_proba(X))
    classes = np.asarray(pipeline.named_steps["model"].classes_)
    if (probability.shape != (len(X),len(classes)) or len(np.unique(classes))!=len(classes)
            or not np.isin(classes,CLASSES).all() or not np.isfinite(probability).all()
            or not np.isclose(probability.sum(axis=1),1).all()
            or np.any(probability<0) or np.any(probability>1)):
        raise ValueError("Model sınıf olasılıkları veya sırası geçersiz")
    columns = dict(zip(classes,probability.T))
    for code in CLASSES:
        output[f"probability_{code}"] = columns.get(code,0.0)


def _prepare(config,frame,schema):
    mode = config.get("mode")
    if mode == "test":
        if (not isinstance(frame,pd.DataFrame) or not 1<=len(frame)<=500 or
                "data_path" in config or "output_dir" in config):
            raise PermissionError("Test modu yalnızca 1–500 satırlık bellek içi test verisi ve geçici çıktı kabul eder")
        if config.get("experiment_group","E0")!="E0" or schema.external:
            raise PermissionError("Smoke test çalıştırıcısı E0 kullanır")
        data = validate(frame.reset_index(drop=True),schema)
        hashed = hashlib.sha256(pd.util.hash_pandas_object(data,index=False).to_numpy().tobytes()).hexdigest()
        return data,hashed,"synthetic_dataframe",None
    if mode == "real":
        if frame is not None:
            raise PermissionError("Gerçek eğitim doğrulanmış dosya ister")
        resolution,task_config = _approve(config,schema)
        path = Path(config["data_path"])
        if config.get("parameter_version"):
            device=config.get("device","cpu")
            check_budget(snapshot(path.parent,gpu=device!="cpu"),profiles()["resources"],device)
        hashed = digest(path)
        if hashed!=task_config["dataset_sha256"]:
            raise PermissionError("Veri SHA-256 kaydı doğrulanan teslimle uyuşmuyor")
        data = load_dataset(path,schema)
        if digest(path)!=hashed:
            raise PermissionError("Veri okunurken değişti")
        return data,hashed,str(path),resolution
    raise ValueError("mode test veya real olmalı")


def _run(config,data,schema,folds,data_hash,source,root):
    run,started = create_run(root)
    task = schema.task
    model_name = config["algorithm"]
    random_state,n_jobs = config.get("random_state",42),config.get("n_jobs",1)
    release = versions()
    rows = []
    try:
        for fold in folds:
            if config.get("parameter_version") and config["mode"]=="real":
                measured=snapshot(root,gpu=config.get("device","cpu")!="cpu")
                conservative_dense=len(data)*max(1,len(schema.features))*8*2
                check_budget(measured,profiles()["resources"],config.get("device","cpu"),
                             estimated_dense_bytes=conservative_dense)
            if config["mode"]=="real" and fold.name not in schema.membership_columns:
                raise PermissionError("Fold bölüm üyeliği eşlemesi gerekli")
            train,evaluation,filters = split_fold(data,schema,fold,config["window_policy"],validated=True)
            first_origin=day(filters["first_evaluation_origin"])
            if config["mode"]=="real" and config.get("evaluation")=="validation":
                if day(config["development_selection_cutoff"])>first_origin:
                    raise ValueError("CV seçim kesimi ilk doğrulama origin’inden ileri")
            if config["mode"]=="real" and config.get("evaluation")=="final_test":
                proof=json.loads(Path(config["selection_path"]).read_text(encoding="utf-8"))
                if max(day(proof["validation_cutoff"]),day(proof["max_available_at"]))>first_origin:
                    raise ValueError("Model seçimi ilk tarihsel test başlangıcında erişilebilir değildi")
            if config.get("pilot") and config.get("pilot_row_limit"):
                limit=config["pilot_row_limit"]
                if type(limit) is not int or limit<1:
                    raise ValueError("Pilot örnek sayısı geçersiz")
                if len(train)>limit:
                    train=train.sample(n=limit,random_state=random_state).sort_index()
            X = select_features(train,schema)
            validate_training_features(X)
            X_eval = select_features(evaluation,schema)
            y = train[schema.target]
            require_aligned(X,y)
            seen = sorted(map(int,y.unique())) if task=="classification" else []
            if task=="classification" and len(seen)<2:
                raise ValueError(f"{fold.name} eğitim bölümünde iki sınıftan az var: {seen}")
            params=dict(config.get("model_params") or {})
            device=config.get("device","cpu")
            if task=="classification" and params.get("num_class")==3 and seen!=[0,1,2]:
                raise ValueError(f"{fold.name} üç sınıflı parametre profili için eğitimde eksik sınıf: {seen}")
            make_model=lambda: create_model(task,model_name,params,random_state=random_state,
                                            n_jobs=n_jobs,categorical=schema.categorical,device=device)
            make_pre=lambda: build_preprocessing_pipeline(task,model_name,schema,config.get("preprocessing"))
            early={"status":"disabled"}
            if config.get("fixed_iterations") and model_name in ITERATIONS:
                params[ITERATIONS[model_name]]=config["fixed_iterations"]
                early={"status":"fixed_from_development","iterations":params[ITERATIONS[model_name]]}
            elif config.get("early_stopping") and model_name in ITERATIONS:
                policy=profiles()["early_stopping"]
                inner=inner_split(train,schema,config["window_policy"],filters["fit_cutoff"],policy["calendar_fraction"])
                with threadpool_limits(limits=n_jobs):
                    count,early=choose_iterations(model_name,inner,schema,make_pre(),make_model,
                                                  policy["patience"],config.get("early_stopping_fallback",policy["fallback_iterations"]))
                params[ITERATIONS[model_name]]=count
            model=make_model()
            configured_model_params=model.get_params()
            if task=="classification" and model_name=="xgboost":
                model=EncodedClasses(model)
            preprocessing=make_pre()
            pipeline=Pipeline([("preprocessing",preprocessing),("model",model)])
            usage_start=process_usage()
            with threadpool_limits(limits=n_jobs), monitor(device!="cpu") as peak:
                t=perf_counter()
                xx=preprocessing.fit_transform(X,y)
                preprocessing_seconds=perf_counter()-t
                t=perf_counter()
                model.fit(xx,y)
                elapsed=perf_counter()-t
                del xx
                actual_device=device
                if model_name=="xgboost":
                    estimator=getattr(model,"estimator_",model)
                    actual_device=json.loads(estimator.get_booster().save_config())["learner"]["generic_param"]["device"]
                    if actual_device!=device:
                        raise RuntimeError(f"XGBoost cihaz değişimi: istenen {device}, fiilî {actual_device}")
                t=perf_counter()
                predicted=pipeline.predict(X_eval)
                prediction_seconds=perf_counter()-t
                output = evaluation[list(dict.fromkeys((*schema.primary_key,
                    *((schema.category,) if schema.category else ()))))].copy()
                output["actual"],output["prediction"] = evaluation[schema.target],predicted
                output["target_available_at"]=evaluation[schema.available]
                output["target_start"]=evaluation[schema.start]
                output["target_end"]=evaluation[schema.end]
                output["evaluation"]=config.get("evaluation","cv")
                output["fold"]=fold.name
                if task=="classification":
                    _probabilities(pipeline,X_eval,output)
                    output["baseline_majority"] = fit_majority(y).predict(np.zeros((len(output),1)))
            usage_end = process_usage()
            groups = list(dict.fromkeys([schema.series,*([schema.category] if schema.category else []),
                                         *([schema.horizon] if schema.uses_horizon else [])]))
            if task=="regression":
                metrics = regression_metrics(output.actual,output.prediction,output[schema.series])
            else:
                metrics = classification_metrics(output.actual,output.prediction)
                metrics["majority_comparison"] = shared_comparison(output,"baseline_majority",classification=True)
            if config.get("baseline_column"):
                column = config["baseline_column"]
                if column not in schema.metadata:
                    raise ValueError("Baseline sütunu şemanın değerlendirme metadata alanında olmalı")
                output["baseline_reference"] = evaluation[column]
                metrics["reference_comparison"] = shared_comparison(
                    output,"baseline_reference",classification=task=="classification",series=schema.series)
            if config.get("seasonal_baseline_column"):
                column=config["seasonal_baseline_column"]
                if column not in schema.metadata:
                    raise ValueError("Mevsimsel baseline sütunu değerlendirme metadata alanında olmalı")
                output["baseline_seasonal"]=evaluation[column]
                metrics["seasonal_comparison"]=shared_comparison(output,"baseline_seasonal",series=schema.series)
            observed_mask = config.get("observed_mask") or schema.observation_columns.get("observed")
            if schema.resolution=="daily" and task=="regression" and observed_mask:
                column = observed_mask
                if column not in (*schema.metadata,*schema.observation_columns.values()):
                    raise ValueError("Gözlem maskesi şemada tanımlanmalı")
                output[column] = evaluation[column]
                weekly = matched_weekly(output,schema.series,schema.origin,schema.horizon,column)
                if config.get("parameter_version"):
                    weekly=weekly.loc[weekly.observed_days.ge(4)]
                metrics["seven_day_aggregate"] = regression_metrics(weekly.actual,weekly.prediction,weekly[schema.series])
            if task=="regression" and schema.uses_horizon:
                by_horizon = grouped_metrics(output,[schema.horizon],task,schema.series)
                available_scores = [row["macro_mae"] for row in by_horizon if np.isfinite(row["macro_mae"])]
                metrics["equal_horizon_macro_mae"] = float(np.mean(available_scores)) if available_scores else np.nan
            if task=="classification" and schema.uses_horizon:
                by_horizon=grouped_metrics(output,[schema.horizon],task,schema.series)
                valid_scores=[row["macro_f1"] for row in by_horizon if np.isfinite(row["macro_f1"])]
                metrics["equal_horizon_macro_f1"]=float(np.mean(valid_scores)) if valid_scores else np.nan
            if schema.resolution=="monthly" and config["window_policy"]=="horizon":
                start,end = expected_windows(evaluation,schema,full=True)
                _,_,eval_start,eval_end = fold.dates()
                extra = output.loc[start.ge(eval_start) & end.le(eval_end) & output.actual.notna()]
                complete = extra.groupby([schema.series,schema.origin])[schema.horizon].transform("nunique").eq(6)
                extra = extra.loc[complete]
                metrics["full_six_month_extra"] = (
                    regression_metrics(extra.actual,extra.prediction,extra[schema.series])
                    if task=="regression" else classification_metrics(extra.actual,extra.prediction))
            identity = dict(run_id=run.name,started_at=started,task=task,resolution=schema.resolution,
                            target_type=config["target_type"],algorithm=model_name,
                            experiment_group=config.get("experiment_group","E0"),fold=asdict(fold),
                            source=source,source_sha256=data_hash,training_rows=len(train),evaluation_rows=len(evaluation),
                            feature_order=list(schema.features),feature_count=len(schema.features),parameters=configured_model_params,
                            random_state=random_state,n_jobs=n_jobs,seconds_fit=elapsed,resources_start=usage_start,
                            preprocessing_seconds=preprocessing_seconds,prediction_seconds=prediction_seconds,
                            load_seconds=config.get("_load_seconds"),
                            peak_resources=peak,device_requested=device,device_actual=actual_device,
                            parameter_version=config.get("parameter_version"),data_version=config.get("data_version"),
                            resource_adjustment_reason=config.get("resource_adjustment_reason"),
                            threshold=config.get("threshold"),observation_rule=config.get("observation_rule"),
                            early_stopping=early,tree_nodes=(sum(tree.tree_.node_count for tree in model.estimators_)
                                if model_name in {"random_forest","extra_trees"} else None),
                            resources_end=usage_end,versions=release,schema=asdict(schema),metrics=metrics,
                            model_version=run.name,model_purpose="evaluation",
                            training_data_end=train[schema.end].max(),
                            last_known_source_date=config.get("last_known_source_date"),
                            first_forecast_origin=evaluation[schema.origin].min(),
                            forecast_origin_range=[evaluation[schema.origin].min(),evaluation[schema.origin].max()],
                            feature_contract_version=config.get("feature_contract_version","synthetic" if config["mode"]=="test" else None),
                            classes=CLASS_NAMES if task=="classification" else None,seen_classes=seen,
                            missing_train_classes=[c for c in CLASSES if c not in seen] if task=="classification" else [],
                            coverage={"train_series":int(train[schema.series].nunique()),
                                      "train_categories":int(train[schema.category].nunique()) if schema.category else None,
                                      "train_horizons":sorted(map(int,train[schema.horizon].unique())) if schema.uses_horizon else None,
                                      "train_origin_min":train[schema.origin].min(),"train_origin_max":train[schema.origin].max()},
                            **filters)
            # Use an internal folder index so arbitrary fold names cannot escape the run.
            directory = run/f"fold_{len(rows)+1}"
            file = save_artifact(directory,pipeline,identity,native=config.get("native_export",False))
            identity["model_bytes"]=file.stat().st_size
            write_json(directory/"metadata.json",identity)
            pd.DataFrame(grouped_metrics(output,groups,task,schema.series)).to_csv(
                directory/"grouped_metrics.csv",index=False,encoding="utf-8-sig")
            output.to_csv(directory/"predictions.csv",index=False,encoding="utf-8-sig")
            with threadpool_limits(limits=n_jobs):
                reloaded = joblib.load(file).predict(X_eval)
            np.testing.assert_allclose(reloaded,predicted)
            del pipeline,model,preprocessing,reloaded,predicted
            gc.collect()
            rows.append(dict(fold=fold.name,**filters,seconds_fit=elapsed,
                             **{k:v for k,v in metrics.items() if np.isscalar(v)}))
        fields = ("mae","rmse","r2","micro_mae","macro_mae") if task=="regression" else ("accuracy","macro_f1","weighted_f1")
        aggregate = fold_summary(rows,fields)
        pd.DataFrame(rows).to_csv(run/"fold_metrics.csv",index=False,encoding="utf-8-sig")
        write_json(run/"RUN.json",dict(run_id=run.name,started_at=started,
                                      finished_at=datetime.now(timezone.utc),status="complete",aggregate=aggregate))
        return {"run_id":run.name,"folds":rows,"aggregate":aggregate,"artifacts_verified":True}
    except Exception as exc:
        write_json(run/"RUN.json",dict(run_id=run.name,started_at=started,status="failed",error=str(exc)))
        raise


def run_training(config,frame=None):
    if config.get("model_purpose","evaluation") != "evaluation":
        raise ValueError("Uygulama modeli için ayrı manuel yeniden eğitim çağrısı gerekli")
    schema = DatasetSchema(**config["schema"])
    if config["algorithm"] not in REGISTRY.get(schema.task,{}):
        raise ValueError("Görev için geçersiz algoritma")
    expected_types = {"minimum","maximum"} if schema.task=="regression" else {"direction"}
    if config.get("target_type") not in expected_types:
        raise ValueError("Hedef türü görevle eşleşmiyor")
    schema.check()
    started=perf_counter()
    data,data_hash,source,resolution = _prepare(config,frame,schema)
    config={**config,"_load_seconds":perf_counter()-started}
    validate_windows(data,schema)
    folds = _folds(config,resolution)
    if config.get("fold_name"):
        folds=[fold for fold in folds if fold.name==config["fold_name"]]
        if len(folds)!=1:
            raise ValueError("Onaylı fold bulunamadı")
    if config["mode"]=="real":
        contract = resolution["tasks"][schema.task]["data_contract"]
        if config.get("feature_contract_version") != contract["version"] or not config.get("last_known_source_date"):
            raise ValueError("Model metadata için onaylı sözleşme sürümü ve kaynak bitişi gerekli")
        day(config["last_known_source_date"])
    if config["mode"]=="test":
        with TemporaryDirectory(prefix="hal_training_test_") as folder:
            return _run(config,data,schema,folds,data_hash,source,folder)
    output=Path(config["output_dir"])/"evaluation"
    with serial_lock(PROJECT/"reports/.supervised_training_lock"):
        result=_run(config,data,schema,folds,data_hash,source,output)
    return {**result,"output":str(output/result["run_id"])}


def application_training_rows(data,schema,cutoff,policy):
    if policy not in {"full","horizon"}:
        raise ValueError("Onaylı hedef pencere politikası gerekli")
    cutoff=day(cutoff)
    start,end = expected_windows(data,schema,full=policy=="full")
    eligible = (end<cutoff) & data[schema.available].le(cutoff) & data[schema.target].notna()
    return data.loc[eligible & effective_observations(data,schema)]


def refit_application(config):
    """Manually fit a separate application model using currently available labels."""
    if config.get("mode")!="real" or config.get("manual_refit_requested") is not True:
        raise PermissionError("Uygulama modeli için açık manuel yeniden eğitim talebi gerekli")
    schema=DatasetSchema(**config["schema"])
    schema.check()
    data,data_hash,source,resolution=_prepare(config,None,schema)
    contract=resolution["tasks"][schema.task]
    if not config.get("approval_scope") and contract.get("final_selection_approved") is not True:
        raise PermissionError("Uygulama modeli için nihai seçim onayı gerekli")
    allowed={"minimum","maximum"} if schema.task=="regression" else {"direction"}
    if config.get("target_type") not in allowed or not config.get("last_known_source_date"):
        raise ValueError("Geçerli hedef ve son kaynak tarihi gerekli")
    cutoff=day(config["model_fit_cutoff"])
    origin=day(config["forecast_origin"])
    source_date=day(config["last_known_source_date"])
    if cutoff>origin or source_date>=origin:
        raise ValueError("Fit kesimi veya kaynak tarihi tahmin başlangıcıyla uyumsuz")
    validate_windows(data,schema)
    training=application_training_rows(data.loc[data[schema.end].le(source_date)],schema,cutoff,config["window_policy"])
    X,y=select_features(training,schema),training[schema.target]
    require_aligned(X,y)
    validate_training_features(X)
    if schema.task=="classification" and y.nunique()<2:
        raise ValueError("Uygulama eğitiminde en az iki sınıf gerekli")
    algorithm=config["algorithm"]
    seed,jobs=config.get("random_state",42),config.get("n_jobs",1)
    parameters=dict(config.get("model_params") or {})
    if config.get("fixed_iterations") and algorithm in ITERATIONS:
        parameters[ITERATIONS[algorithm]]=config["fixed_iterations"]
    model=create_model(schema.task,algorithm,parameters,random_state=seed,n_jobs=jobs,
                       categorical=schema.categorical,device=config.get("device","cpu"))
    params=model.get_params()
    if schema.task=="classification" and algorithm=="xgboost":
        model=EncodedClasses(model)
    pipeline=Pipeline([("preprocessing",build_preprocessing_pipeline(schema.task,algorithm,schema,config.get("preprocessing"))),
                       ("model",model)])
    run,started=create_run(Path(config["output_dir"])/"application")
    try:
        with serial_lock(PROJECT/"reports/.supervised_training_lock"), threadpool_limits(limits=jobs):
            pipeline.fit(X,y)
        metadata=dict(model_version=run.name,model_purpose="application",algorithm=algorithm,parameters=params,
                      training_rows=len(training),fit_cutoff=cutoff,training_data_end=training[schema.end].max(),
                      last_known_source_date=source_date,forecast_origin=origin,
                      feature_contract_version=contract["data_contract"]["version"],feature_order=list(schema.features),
                      source=source,source_sha256=data_hash,versions=versions())
        metadata.update(resolution=schema.resolution,task=schema.task,target_type=config["target_type"],
                        data_version=config.get("data_version"),schema=asdict(schema),
                        horizons={"daily":7,"weekly":4,"monthly":6}[schema.resolution],
                        selection_sha256=config.get("selection_sha256"))
        model_path=save_artifact(run/"model",pipeline,metadata,native=config.get("native_export",False))
        with threadpool_limits(limits=jobs):
            sample=X.iloc[:128]
            np.testing.assert_allclose(joblib.load(model_path).predict(sample),pipeline.predict(sample))
        write_json(run/"model"/"SHA256.json",{file.name:digest(file) for file in (run/"model").iterdir() if file.is_file()})
        write_json(run/"RUN.json",dict(run_id=run.name,started_at=started,status="complete",model_purpose="application"))
        return run
    except Exception as exc:
        write_json(run/"RUN.json",dict(run_id=run.name,started_at=started,status="failed",error=str(exc)))
        raise
