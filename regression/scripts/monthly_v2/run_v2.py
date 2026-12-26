"""Monthly V2 experiments, independently journaled from V1."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from common.data.contracts import validate_contract
from common.data.dataset import DatasetSchema, load_dataset, select_features
from common.evaluation.metrics import regression_metrics
from common.evaluation.uncertainty import apply_monthly_intervals, calibrate_monthly, interval_metrics
from common.preprocessing.pipeline_factory import build_preprocessing_pipeline, validate_training_features
from common.splitting.temporal import Fold, day, split_fold, validate_windows
from common.training import cli
from common.training.artifacts import digest, write_json
from common.training.checkpoints import Journal, atomic_json, serial_lock
from common.training.early_stopping import ITERATIONS, choose_iterations, inner_split
from common.training.hyperparameters import profiles
from common.training.model_registry import create_model
from common.training.selection import available_predictions, evaluate_price_pair, primary_metrics, rank_candidates
from common.training.training_runner import application_training_rows
from common.utils.resources import versions
from common.utils.training_resources import check_budget, monitor, snapshot
from v2_model import MonthlyPriceModel, reference_table, reference_values


PROJECT = Path(__file__).resolve().parents[3]
WORK = Path(__file__).resolve().parent
OUTPUT = WORK / "output"
RUNS = OUTPUT / "results"
REPORT = OUTPUT / "reports"
MODELS = OUTPUT / "models"
PLOTS = OUTPUT / "plots"
CONFIGS = OUTPUT / "configs"
INPUT = PROJECT / "data/regression/burak_17_1"
V1 = PROJECT / "regression/results/burak_17_1"
DATE_POLICY = cli._config("monthly_config")["date_policy"]
CV = [Fold(**x) for x in DATE_POLICY["folds"]]
VALIDATION = Fold(**DATE_POLICY["validation"])
TEST = Fold(**DATE_POLICY["final_test"])
KEYS = ["fold", "series_id", "forecast_origin", "horizon"]
BASELINES = {"Naive":"baseline_reference", "Seasonal Naive":"baseline_seasonal"}
TARGETS = ("minimum", "maximum")
JOB_LIMIT = 8
VERSION = "monthly-v2.1-experiments"
REFERENCE_MIN = 100
LEDGER = []


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def log(message):
    print(f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S} {message}", flush=True)


def tables(name, rows):
    pd.DataFrame(rows).to_csv(REPORT / f"{name}.csv", index=False, encoding="utf-8-sig")


def protect():
    manifest = WORK / "protected.json"
    if manifest.exists():
        expected = load(manifest)
        for path, sha in expected.items():
            if digest(path) != sha:
                raise RuntimeError(f"Korunan kaynak değişti: {path}")
        return len(expected)
    source = PROJECT / "reports/stage_06_training_infrastructure/PROTECTED_SHA256.json"
    hashes = {str(PROJECT / row["path"]): row["Hash"].lower() for row in load(source)}
    for path, sha in hashes.items():
        if digest(path) != sha:
            raise RuntimeError(f"Önceki SHA-256 ile uyuşmuyor: {path}")
    for directory in (PROJECT / "regression/models/burak_17_1",
                      PROJECT / "reports/stage_07_09_regression/final"):
        for path in directory.rglob("*"):
            if path.is_file():
                hashes[str(path)] = digest(path)
    for path in [*V1.glob("selection-*"), *[PROJECT / "configs" / f for f in
                 ("training_config.json", "monthly_config.json", "burak_17_1_training_scope.json")],
                 INPUT / "adapter/monthly.parquet", INPUT / "source/monthly_price_observations.parquet"]:
        hashes[str(path)] = digest(path)
    atomic_json(manifest, hashes)
    return len(hashes)


def monthly_reference():
    """Prove previous complete calendar month, publication and observation eligibility."""
    path = INPUT / "source/monthly_price_observations.parquet"
    raw = pd.read_parquet(path)
    clean = pd.read_csv(PROJECT / "data/common/hal_fiyatlari_clean.csv", usecols=["date","series_id"],
                        parse_dates=["date"])
    return reference_table(raw,clean)


def load_inputs():
    manifests = load(INPUT / "adapter/final_manifest.json")["tasks"]
    all_refs = monthly_reference()
    sources, old_cv, old_val, audits = {}, {}, {}, []
    for item in manifests:
        if item["resolution"] != "monthly":
            continue
        target = item["target_type"]
        group = item["groups"]["E0"]
        schema = DatasetSchema(**group["schema"])
        config = cli._config("monthly_config")["tasks"]["regression"]
        validate_contract(config["data_contract"], schema, cli._config("project_scope")["source"]["sha256"])
        path = Path(group["data_path"])
        assert digest(path) == group["dataset_sha256"] == config["dataset_sha256"]
        frame = load_dataset(path, schema)
        validate_windows(frame, schema)
        frame["_monthly_reference"] = reference_values(frame,all_refs,target,"_monthly_reference")
        # Legacy last-completed and previous calendar-year references are verified
        # with the actual monthly history carried by the same audited delivery.
        for base, season in ((group["baseline_column"], False), (group["seasonal_baseline_column"], True)):
            expected = reference_values(frame,all_refs,target,base)
            got = frame[base].to_numpy()
            assert np.allclose(got,expected,rtol=1e-8,atol=1e-8,equal_nan=True),base
        splits = {}
        # Test metadata is audited upfront. Its prediction/metric path remains gated.
        for fold in [*CV, VALIDATION, TEST]:
            train, evaluation, proof = split_fold(frame, schema, fold, "horizon", validated=True)
            assert train[schema.available].le(day(fold.cutoff)).all()
            assert max(day(fold.cutoff), day(item["test_selection_cutoff" if fold == TEST else "cv_selection_cutoff"])
                       if fold in {TEST, VALIDATION} else day(fold.cutoff)) <= day(proof["first_evaluation_origin"])
            splits[fold.name] = (train, evaluation, proof)
            audits.append(dict(target=target, fold=fold.name, train=len(train), evaluation=len(evaluation),
                               qualified_reference_train=int(train._monthly_reference.gt(0).sum()), **proof))
        sources[target] = dict(item=item, schema=schema, group=group, frame=frame, splits=splits)
        old_cv[target] = {f"V1-{rows[0][0]['algorithm']}": pd.concat([x[2] for x in rows], ignore_index=True)
                          for rows in cli.result_files(V1,item,{"e0"}).values()}
        old_val[target] = {f"V1-{rows[0][0]['algorithm']}": rows[0][2]
                           for rows in cli.result_files(V1,item,{"validation"}).values()}
        assert len(old_cv[target]) == 4 and len(old_val[target]) == 2
    tables("veri_ve_sizinti_denetime", audits)
    return sources, old_cv, old_val


def make_candidate(stage, algo, representation="nominal", *, residual_ref=None, overrides=None,
                   device=None, suffix="", decay=False, fixed=None):
    if algo == "tree":
        params = {"criterion":"squared_error","max_depth":8,"min_samples_split":20,"min_samples_leaf":20}
        return dict(name=stage+"-tree", stage=stage, algorithm=algo, representation=representation,
                    reference=None, device="cpu", params=params, jobs=1, preprocessing={}, decay=False, fixed=None)
    chosen_device = device or profiles()["models"][algo]["device"]
    setting = cli.settings("regression",algo,device=chosen_device)
    params = setting["model_params"]
    if algo in ITERATIONS:
        params[ITERATIONS[algo]] = 300
    params.update(overrides or {})
    return dict(name=f"{stage}-{algo}{suffix}", stage=stage, algorithm=algo, representation=representation,
                reference="_monthly_reference" if representation=="log" else residual_ref,
                device=chosen_device, params=params, jobs=min(setting["n_jobs"],JOB_LIMIT),
                preprocessing=setting["preprocessing"], decay=decay, fixed=fixed)


def model_input(data, schema, ref):
    X = select_features(data,schema)
    if ref:
        X = X.assign(**{ref:data[ref]})
    return X


def target_for(train, schema, candidate):
    column = candidate["reference"]
    if column:
        ref = train[column]
        train = train.loc[np.isfinite(ref) & ref.gt(0)]
    y = train[schema.target]
    if candidate["representation"] == "log":
        train = train.loc[y.gt(0)].copy()
        y = np.log(train[schema.target] / train[column])
    elif candidate["representation"] == "residual":
        train = train.copy()
        y = y - train[column]
    if not np.isfinite(y).all() or train.empty:
        raise ValueError("Geçerli dönüşümlü eğitim hedefi yok")
    return train, y


def fit_model(data, train, candidate, fit_cutoff, fixed=None):
    schema = data["schema"]
    train, y = target_for(train,schema,candidate)
    algorithm, ref = candidate["algorithm"], candidate["reference"]
    params = dict(candidate["params"])
    jobs, device = candidate["jobs"], candidate["device"]
    X = model_input(train,schema,ref)
    validate_training_features(select_features(train,schema))

    def estimator():
        if algorithm == "tree":
            return DecisionTreeRegressor(random_state=42, **params)
        return create_model("regression",algorithm,params,random_state=42,n_jobs=jobs,
                            categorical=schema.categorical,device=device)

    def preprocessor():
        if algorithm == "tree":
            # Same median+indicator and unknown-category handling used in V1.
            base = build_preprocessing_pipeline("regression","linear",schema,{"scale_numeric":False})
            return base
        return build_preprocessing_pipeline("regression",algorithm,schema,candidate["preprocessing"])

    elapsed, native_fits = monotonic(), 0
    early = {"status":"disabled"}
    with threadpool_limits(limits=jobs), monitor(device!="cpu") as peak:
        if algorithm in ITERATIONS:
            max_iter = params[ITERATIONS[algorithm]]
            if fixed or candidate["fixed"]:
                count = fixed or candidate["fixed"]
                early = {"status":"fixed_from_development","iterations":count}
            else:
                changed = train.assign(**{schema.target:y})
                cuts = profiles()["early_stopping"]
                inner = inner_split(changed,schema,"horizon",fit_cutoff,cuts["calendar_fraction"])
                count, early = choose_iterations(algorithm,inner,schema,preprocessor(),estimator,
                                                 cuts["patience"],max_iter)
                native_fits += int(early["status"]=="tuned_on_inner_training")
            params[ITERATIONS[algorithm]] = count
        pipeline = Pipeline([("preprocessing",preprocessor()),("model",estimator())])
        kwargs = {}
        if candidate["decay"]:
            ages = (day(fit_cutoff) - train[schema.end]).dt.days
            assert ages.ge(0).all()
            kwargs["model__sample_weight"] = np.exp2(-ages/(36*365.2425/12))
        pipeline.fit(X,y,**kwargs)
        native_fits += 1
    model = MonthlyPriceModel(pipeline,candidate["representation"],schema.features,ref)
    return model, dict(seconds_fit=monotonic()-elapsed,native_fits=native_fits,peak_resources=peak,
                       fit_cutoff=fit_cutoff,training_rows=len(train), early_stopping=early,
                       effective_params=pipeline.named_steps["model"].get_params())


def prediction_frame(data, model, evaluation, stage, fold):
    schema, group = data["schema"], data["group"]
    frame = evaluation[[schema.series,schema.origin,schema.horizon,schema.start,schema.end,schema.available,
                         schema.category,schema.target,group["baseline_column"],group["seasonal_baseline_column"]]].copy()
    frame.columns = ["series_id","forecast_origin","horizon","target_start","target_end","target_available_at",
                     "category","actual","baseline_reference","baseline_seasonal"]
    with threadpool_limits(limits=JOB_LIMIT):
        frame["prediction"] = model.predict(model_input(evaluation,schema,model.reference_column))
    frame["fold"], frame["evaluation"] = fold.name, stage
    return frame


def experiment(target, data, candidate, fold, stage="cv", frozen=None):
    fixed = None if frozen is None else frozen["fixed_iterations"]
    key = dict(version=VERSION, target=target, candidate=candidate, stage=stage, fold=asdict(fold),
               dataset=data["group"]["dataset_sha256"], frozen_sha=None if frozen is None else digest(CONFIGS/f"selection-{target}.json"))
    journal = Journal(RUNS,key)
    folder = journal.completed()
    if folder is None:
        if stage=="final_test":
            assert frozen["candidate"]==candidate and day(frozen["cutoff"]) <= day(data["splits"][fold.name][2]["first_evaluation_origin"])
            assert digest(CONFIGS/f"selection-{target}.json")==load(CONFIGS/"selections_sha256.json")[target]
        train,evaluation,_ = data["splits"][fold.name]
        log(f"{stage} {target} {candidate['name']} {fold.name}")
        attempt = journal.start()
        attempt.mkdir()
        started, wall_time = monotonic(), datetime.now(timezone.utc)
        try:
            check_budget(snapshot(OUTPUT,gpu=candidate["device"]!="cpu"),profiles()["resources"],candidate["device"])
            model, meta = fit_model(data,train,candidate,fold.cutoff,fixed=fixed)
            preds = prediction_frame(data,model,evaluation,stage,fold)
            metrics = regression_metrics(preds.actual,preds.prediction,preds.series_id)
            if not metrics["n"]:
                raise ValueError("Hiç geçerli tahmin yok")
            meta.update(metrics=metrics,candidate=candidate,target=target,schema=asdict(data["schema"]),
                        seconds_total=monotonic()-started,versions=versions(),started_at=wall_time,finished_at=datetime.now(timezone.utc),
                        dataset_sha256=data["group"]["dataset_sha256"],data_version="burak-17.1",horizons=list(range(1,7)))
            write_json(attempt/"metadata.json",meta)
            preds.to_csv(attempt/"predictions.csv",index=False,encoding="utf-8")
            rows = [{"horizon":h,**regression_metrics(p.actual,p.prediction,p.series_id)}
                    for h,p in preds.groupby("horizon")]
            pd.DataFrame(rows).to_csv(attempt/"grouped_metrics.csv",index=False)
            if stage=="final_test":
                joblib.dump(model,attempt/"pipeline.joblib")
            atomic_json(attempt/"fold_result.json",{"run_id":journal.key,"verified":True})
            journal.complete(attempt)
            folder = attempt
        except Exception as exc:
            journal.write("FAILED",attempt=attempt.name,error=str(exc))
            raise
    meta = load(folder/"metadata.json")
    LEDGER.append(dict(target=target, candidate=candidate["name"],fold=fold.name,stage=stage,
                       device=candidate["device"], status="COMPLETED",experiment_id=journal.key,
                       **{k:meta[k] for k in ("seconds_fit","seconds_total","native_fits","training_rows")}))
    return pd.read_csv(folder/"predictions.csv",dtype={"series_id":"string"}),meta,folder


def comparison(frames, *, cutoff=None):
    """Score the same labeled observations in every included candidate."""
    indexed = {}
    for name, frame in frames.items():
        if cutoff:
            frame = available_predictions(frame,cutoff)
        frame = frame.loc[np.isfinite(frame.actual) & np.isfinite(frame.prediction)]
        indexed[name] = frame.set_index(KEYS,verify_integrity=True)
    shared = next(iter(indexed.values())).index
    for data in indexed.values():
        shared = shared.intersection(data.index,sort=False)
    if not len(shared):
        raise ValueError("Adayların ortak geçerli tahminleri yok")
    result = {name:data.loc[shared].reset_index() for name,data in indexed.items()}
    first = next(iter(result.values())).actual
    for frame in result.values():
        np.testing.assert_allclose(frame.actual, first, rtol=1e-10, atol=1e-10)
    return result


def score(frame):
    fold = {name:primary_metrics(group,"regression","monthly") for name,group in frame.groupby("fold")}
    if not fold or not np.isfinite(list(fold.values())).all():
        raise ValueError("Sonlu aylık seçim skoru yok")
    result = regression_metrics(frame.actual,frame.prediction,frame.series_id)
    return {**result,"primary":float(np.mean(list(fold.values()))),"std":float(np.std(list(fold.values()))),
            "fold_scores":fold}


def primary_horizons(frame, folds):
    for fold,count in frame.groupby("fold").horizon.nunique().items():
        if count != 6:
            raise ValueError(f"{fold}: ortak kapsamda altı vade gerekli")
    assert frame.fold.nunique()==folds


def fit_cv(target,data,candidate):
    completed = []
    try:
        for fold in CV:
            completed.append(experiment(target,data,candidate,fold))
            tables("fit_kaydi",LEDGER)
            gc.collect()
    except Exception as exc:
        LEDGER.append(dict(target=target,candidate=candidate["name"],fold=fold.name,stage="cv",
                           device=candidate["device"],status="FAILED",error=str(exc)))
        tables("fit_kaydi",LEDGER)
        log(f"BAŞARISIZ {target} {candidate['name']} {fold.name}: {exc}")
        return None
    return candidate, pd.concat([row[0] for row in completed],ignore_index=True), [row[1] for row in completed]


def development_baseline(old, cutoff):
    frame = next(iter(old.values()))
    frame=available_predictions(frame,cutoff).dropna(subset=list(BASELINES.values()))
    actual = {label:score(frame.assign(prediction=frame[col]))["primary"] for label,col in BASELINES.items()}
    primary_horizons(frame,3)
    winner=min(actual,key=actual.get)
    return BASELINES[winner],dict(selected=winner,common_n=len(frame),scores=actual,cutoff=cutoff)


def descriptors(target,data,reference):
    physical_ref = data["group"]["baseline_column" if reference=="baseline_reference" else "seasonal_baseline_column"]
    result = [
        make_candidate("V2.1","tree"),
        *[make_candidate("V2.2",algo,"log") for algo in ("linear","lightgbm","catboost")],
        *[make_candidate("V2.3",algo,"residual",residual_ref=physical_ref) for algo in ("lightgbm","catboost")],
        make_candidate("V2.4","lightgbm",overrides={"objective":"regression_l1","metric":"mae"}),
        make_candidate("V2.4","catboost",overrides={"loss_function":"MAE","eval_metric":"MAE"}),
    ]
    return result


def cv_rank(data, candidates, previous):
    frames = previous | {name:value[1] for name,value in candidates.items()}
    cutoff=data["item"]["cv_selection_cutoff"]
    common = comparison(frames,cutoff=cutoff)
    for f in common.values():
        primary_horizons(f,3)
    return {key:score(value) for key,value in common.items()},common


def tune(target,data,records,previous,deadline,trial_cap):
    try:
        import optuna
    except (ImportError, OSError) as exc:
        log(f"V2.5 çalışamadı: {exc}")
        return [],dict(status="skipped",reason=str(exc),completed=0), []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    all_scores,_=cv_rank(data,records,previous)
    conducted=[]
    results = []
    for algo in ("lightgbm","catboost"):
        matching=[entry for name,entry in records.items() if entry[0]["algorithm"]==algo and
                  entry[0]["stage"] in {"V2.2","V2.3","V2.4"}]
        if not matching or monotonic() > deadline:
            continue
        old_name=f"V1-{algo}"
        base=min(matching,key=lambda item:all_scores[item[0]["name"]]["primary"])
        if all_scores[old_name]["primary"] < all_scores[base[0]["name"]]["primary"]:
            params=make_candidate("V1-nominal",algo)
            template=previous[old_name]
        else:
            params,template,_=base
        scope=comparison({"template":template,old_name:previous[old_name]},
                         cutoff=data["item"]["cv_selection_cutoff"])["template"][KEYS].copy()
        primary_horizons(scope,3)
        study=optuna.create_study(direction="minimize",sampler=optuna.samplers.TPESampler(seed=42))
        def objective(trial):
            trial_started=monotonic()
            if algo=="lightgbm":
                depth=trial.suggest_int("max_depth",3,10)
                changes=dict(learning_rate=trial.suggest_float("learning_rate",.01,.10,log=True),
                    n_estimators=trial.suggest_int("n_estimators",300,800,step=50),max_depth=depth,
                    num_leaves=trial.suggest_int("num_leaves",7,min(63,2**depth)),
                    min_child_samples=trial.suggest_int("min_child_samples",10,100),
                    reg_alpha=trial.suggest_float("reg_alpha",.0001,10,log=True),
                    reg_lambda=trial.suggest_float("reg_lambda",.001,10,log=True),
                    subsample=trial.suggest_float("subsample",.7,1.0),colsample_bytree=trial.suggest_float("colsample_bytree",.7,1.0))
            else:
                changes=dict(learning_rate=trial.suggest_float("learning_rate",.01,.10,log=True),
                    iterations=trial.suggest_int("iterations",300,800,step=50),depth=trial.suggest_int("depth",4,8),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg",1,10),random_strength=trial.suggest_float("random_strength",0,2),
                    bagging_temperature=trial.suggest_float("bagging_temperature",0,2))
            candidate=params | dict(name=f"V2.5-{algo}-t{trial.number+1}",stage="V2.5",
                                     params=params["params"] | changes)
            result=fit_cv(target,data,candidate)
            row=dict(target=target,algorithm=algo,representation=params["representation"],trial=trial.number+1,
                     parameters=json.dumps(candidate["params"]),seconds=monotonic()-trial_started,
                     status="FAILED" if result is None else "COMPLETED")
            if result is None:
                conducted.append(row)
                raise optuna.TrialPruned("fit başarısız")
            joined=scope.merge(result[1],on=KEYS,how="left",validate="one_to_one")
            if joined.prediction.isna().any():
                row["status"]="FAILED"
                conducted.append(row)
                raise optuna.TrialPruned("Önceden sabitlenmiş ortak kapsam eksik")
            measured=score(joined)
            conducted.append(row | {"primary":measured["primary"],"folds":json.dumps(measured["fold_scores"]),"n":len(joined)})
            results.append(result)
            return measured["primary"]
        study.optimize(objective,n_trials=trial_cap,timeout=max(0,deadline-monotonic()))
    return results,dict(status="completed" if conducted else "skipped",completed=sum(x["status"]=="COMPLETED" for x in conducted)),conducted


def coverage_metrics(target,phase,name,frame,full_n):
    return dict(target=target,stage=phase,model=name,coverage=float(np.isfinite(frame.prediction).sum()/full_n),
                **score(frame))


def freeze_models(data, previous_cv, previous_val, candidates):
    cv_rows, val_rows, selections = [], [], {}
    for target in TARGETS:
        record = data[target]
        rowset=candidates[target]
        scores, common=cv_rank(record,rowset,previous_cv[target])
        for name,shared in common.items():
            frame=previous_cv[target].get(name) if name in previous_cv[target] else rowset[name][1]
            available=available_predictions(frame,record["item"]["cv_selection_cutoff"])
            cv_rows.append(coverage_metrics(target,"cv-full",name,available,len(available)))
            cv_rows.append(coverage_metrics(target,"cv-common",name,shared,len(available)))
        leading=[name for name in rank_candidates({k:v for k,v in scores.items() if k in rowset},"regression")][:2]
        assert len(leading)==2, "Ana doğrulama için iki V2 adayı gerekli"
        old=cli.read_frozen(V1,record["item"])
        old_name=f"V1-{old['algorithm']}"
        calculated={}
        for name in leading:
            try:
                calculated[name]=experiment(target,record,rowset[name][0],VALIDATION,"validation")[0]
                tables("fit_kaydi",LEDGER)
            except Exception as exc:
                LEDGER.append(dict(target=target,candidate=name,fold="validation",stage="validation",status="FAILED",error=str(exc)))
                log(f"Doğrulama başarısız: {name}: {exc}")
        assert calculated, "İki aday da doğrulamada başarısız"
        full={old_name:previous_val[target][old_name]} | calculated
        cutoff=record["item"]["test_selection_cutoff"]
        comparable=comparison(full,cutoff=cutoff)
        ranking={}
        for name, frame in full.items():
            available=available_predictions(frame,cutoff)
            primary_horizons(comparable[name],1)
            val_rows.append(coverage_metrics(target,"validation-nominal",name,frame,len(frame)))
            val_rows.append(coverage_metrics(target,"validation-accessible",name,available,len(available)))
            val_rows.append(coverage_metrics(target,"validation-common",name,comparable[name],len(available)))
            ranking[name]=score(comparable[name]) | {"std":scores[name]["std"],"external":False}
        ranking=rank_candidates(ranking,"regression")
        winner=ranking[0]
        baseline=score(comparable[old_name])["primary"]
        best=score(comparable[winner])["primary"]
        if winner!=old_name and best>=baseline:
            winner=old_name
            best=baseline
        kept=winner==old_name
        iterations=[] if kept else [meta["early_stopping"].get("iterations") for meta in rowset[winner][2]]
        iterations=[x for x in iterations if x]
        selected=dict(target=target,winner=winner,old=old_name,v1_retained=kept,primary=best,
                      v1_common_primary=baseline,cutoff=cutoff,reference_correction=old["correction_policy"],
                      candidate=None if kept else rowset[winner][0], feature_order=list(record["schema"].features),
                      data_hash=record["group"]["dataset_sha256"],fixed_iterations=int(np.median(iterations)) if iterations else None)
        path=CONFIGS/f"selection-{target}.json"
        if path.exists():
            assert load(path)==selected, "Dondurulmuş seçim değişti"
        else:
            atomic_json(path,selected)
        selections[target]=(selected,comparable)
    tables("cv_v1_v2",cv_rows)
    tables("ana_dogrulama",val_rows)
    atomic_json(CONFIGS/"selections_sha256.json",{t:digest(CONFIGS/f"selection-{t}.json") for t in TARGETS})
    return selections


def test_reference(data):
    item=data["item"]
    old=cli.read_frozen(V1,item)
    tag=cli.tag(item)
    verified=[]
    for status in V1.glob("*/status.json"):
        record=load(status)
        key=record["identity"]
        if key["stage"]=="test" and (key["resolution"],key["task"],key["target_type"])==tag and key["algorithm"]==old["algorithm"]:
            result=Journal(V1,key).completed()
            if result and digest(result/"selection.json")==digest(cli.frozen_path(V1,item)):
                verified.append(result)
    folder,=verified
    return pd.read_csv(folder/"predictions.csv",dtype={"series_id":"string"}).rename(columns={"reference_date":"forecast_origin"})


def calibration(target,selections):
    frozen,comparable=selections[target]
    frame=comparable[frozen["winner"]]
    fit=calibrate_monthly(frame.assign(partition="validation",out_of_sample=True),min_samples=REFERENCE_MIN,
                          cutoff=frozen["cutoff"])
    path=CONFIGS/f"calibration-{target}.csv"
    fit.to_csv(path,index=False,encoding="utf-8-sig")
    return path


def pair(low,high,policy):
    keys=["series_id","forecast_origin","horizon"]
    fields=[*keys,"actual","prediction","evaluation","target_available_at","target_start","target_end"]
    result=low[fields].merge(high[fields],on=keys,suffixes=("_min","_max"),validate="one_to_one")
    for c in ("evaluation","target_available_at","target_start","target_end"):
        assert result[f"{c}_min"].eq(result[f"{c}_max"]).all()
        result[c]=result.pop(f"{c}_min")
        result.pop(f"{c}_max")
    result=result.rename(columns={"prediction_min":"predicted_min","prediction_max":"predicted_max"})
    result=result.loc[np.isfinite(result[["actual_min","actual_max","predicted_min","predicted_max"]]).all(axis=1)]
    return evaluate_price_pair(result,policy=policy)


def interval_results(frame, path, target):
    calibrated=pd.read_csv(path)
    intervals=apply_monthly_intervals(frame,calibrated)
    rows=[]
    for horizon, group in intervals.groupby("horizon"):
        c=calibrated.loc[calibrated.horizon.eq(horizon)].iloc[0]
        rows.append(dict(target=target,horizon=horizon,calibration_n=c.n,calibration_origins=c.unique_origins,
                         goal=.90,**interval_metrics(group.actual,group.lower,group.upper)))
    tables(f"aralik_tahminleri_{target}",intervals)
    return rows


def publish_model(model,destination,data,metadata,evaluation,predictions):
    destination.mkdir(parents=True,exist_ok=True)
    path=destination/"pipeline.joblib"
    spec=data["schema"]
    candidates=evaluation if not model.reference_column else evaluation.loc[evaluation[model.reference_column].gt(0)]
    sample=candidates.iloc[:128]
    X=model_input(sample,spec,model.reference_column)
    expected=model.predict(X)
    assert np.isfinite(expected).any(), "Yeniden yükleme örneği tahmin içermiyor"
    joblib.dump(model,path)
    shutil.copy2(WORK/"v2_model.py",destination/"v2_model.py")
    write_json(destination/"metadata.json",metadata | {"schema":asdict(spec),"feature_order":list(spec.features),
                "model_input_reference":model.reference_column,"representation":model.representation,
                "data_version":"burak-17.1","horizons":list(range(1,7)),"versions":versions()})
    X.to_parquet(destination/"reload_sample.parquet",index=False)
    np.save(destination/"reload_expected.npy",expected)
    env=os.environ.copy()
    env.update(PYTHONPATH=str(PROJECT),PYTHONDONTWRITEBYTECODE="1")
    command="import joblib,numpy as np,pandas as pd; m=joblib.load('pipeline.joblib'); np.testing.assert_allclose(m.predict(pd.read_parquet('reload_sample.parquet')),np.load('reload_expected.npy'),equal_nan=True)"
    subprocess.run([sys.executable,"-B","-c",command],cwd=destination,env=env,check=True)
    atomic_json(destination/"SHA256.json",{p.name:digest(p) for p in destination.iterdir() if p.is_file() and p.name!="SHA256.json"})
    if predictions is not None:
        reproduced=model.predict(model_input(evaluation,spec,model.reference_column))
        np.testing.assert_allclose(reproduced,predictions.prediction,equal_nan=True)
    return dict(target=metadata["target"],purpose=metadata["purpose"],directory=str(destination),
                pipeline_sha256=digest(path),reload="passed")


def baseline_tables(frame, target, name, scope):
    results=[]
    denominator=int(np.isfinite(frame.actual).sum())
    for comparison_name, methods in [("üçlü",["prediction",*BASELINES.values()]),
                                      *[(name,["prediction",col]) for name,col in BASELINES.items()]]:
        shared=frame.loc[np.isfinite(frame[["actual",*methods]].to_numpy(dtype=float)).all(axis=1)]
        if not len(shared):
            continue
        ml=score(shared)["primary"]
        for method in methods:
            s=score(shared.assign(prediction=shared[method]))
            results.append(dict(target=target,model=name,scope=scope,comparison=comparison_name,method=method,
                                coverage=len(shared)/denominator,model_minus_method=ml-s["primary"],**s))
    return results


def historical(data,selections):
    cal, history, raw_results, horizon_rows, product_rows, category_rows, base_rows, intervals, exports = {},{},[],[],[],[],[],[],[]
    catalog=pd.read_csv(INPUT/"source/product_coverage_report.csv",usecols=["series_id","product_name"]).set_index("series_id")
    for target in TARGETS:
        cal[target]=calibration(target,selections)
    minimum,maximum=(selections[t][0] for t in TARGETS)
    assert minimum["reference_correction"]==maximum["reference_correction"]
    policy=minimum["reference_correction"]
    validation_low=selections["minimum"][1][minimum["winner"]]
    validation_high=selections["maximum"][1][maximum["winner"]]
    # Apply the correction policy frozen in development when producing interval residuals.
    val_pair,_=pair(validation_low,validation_high,policy)
    midpoint_input=val_pair.assign(actual=val_pair.actual_midpoint,
        prediction=val_pair.predicted_midpoint if policy=="raw" else val_pair.corrected_midpoint,
        partition="validation",out_of_sample=True)
    calmid=CONFIGS/"calibration-midpoint.csv"
    calibrate_monthly(midpoint_input,min_samples=REFERENCE_MIN,cutoff=minimum["cutoff"]).to_csv(calmid,index=False,encoding="utf-8-sig")
    atomic_json(CONFIGS/"calibration_sha256.json",{p.name:digest(p) for p in [*cal.values(),calmid]})
    for t in TARGETS:
        assert digest(CONFIGS/f"selection-{t}.json")==load(CONFIGS/"selections_sha256.json")[t]
    for target in TARGETS:
        record=data[target]
        frozen,_=selections[target]
        old=test_reference(record)
        new=old
        if not frozen["v1_retained"]:
            new,meta,folder=experiment(target,record,frozen["candidate"],TEST,"final_test",frozen)
            model=joblib.load(folder/"pipeline.joblib")
            evaluation=record["splits"][TEST.name][1]
            info=meta | {"selection_sha256":digest(CONFIGS/f"selection-{target}.json"),"purpose":"evaluation",
                         "reference_policy":frozen["candidate"]["reference"]}
            exports.append(publish_model(model,MODELS/"evaluation"/target,record,info,evaluation,new))
            cutoff,origin="2026-10-27","2026-11-01"
            schema=record["schema"]
            train=application_training_rows(record["frame"].loc[record["frame"][schema.end].le("2026-10-26")],
                                            schema,day(cutoff),"horizon")
            log(f"deployment {target} {frozen['winner']}")
            model,meta=fit_model(record,train,frozen["candidate"],cutoff,fixed=frozen["fixed_iterations"])
            deploy=meta | {"target":target,"candidate":frozen["candidate"],"purpose":"deployment",
                "selection_sha256":digest(CONFIGS/f"selection-{target}.json"),"dataset_sha256":frozen["data_hash"],
                "forecast_origin":origin,"source_last_date":"2026-10-26",
                "reference_policy":frozen["candidate"]["reference"]}
            # Development features are sufficient for independent artifact reload.
            exports.append(publish_model(model,MODELS/"deployment"/target,record,deploy,train.tail(500),None))
            LEDGER.append(dict(target=target,candidate=frozen["winner"],fold="deployment",stage="deployment",
                               status="COMPLETED",seconds_fit=meta["seconds_fit"],native_fits=meta["native_fits"],
                               training_rows=meta["training_rows"]))
            tables("fit_kaydi",LEDGER)
        history[target]={"V1":old,"seçim":new}
        both=comparison(history[target])
        assert len(both["V1"])==len(both["seçim"])
        for scope, frames in (("tam",history[target]),("ortak",both)):
            for name, frame in frames.items():
                raw_results.append(coverage_metrics(target,scope,name,frame,len(history[target][name])))
                base_rows.extend(baseline_tables(frame,target,name,scope))
                for h,group in frame.groupby("horizon"):
                    horizon_rows.append(dict(target=target,scope=scope,model=name,horizon=h,**score(group)))
                named=frame.join(catalog,on="series_id")
                for column,rows in (("product_name",product_rows),("category",category_rows)):
                    for label,group in named.groupby(column,dropna=False):
                        values=regression_metrics(group.actual,group.prediction,group.series_id)
                        rows.append(dict(target=target,scope=scope,model=name,label=label,
                                         bias=(group.prediction-group.actual).mean(),mean_actual=group.actual.mean(),
                                         median_actual=group.actual.median(),std_actual=group.actual.std(ddof=0),**values))
        endpoints=new.loc[np.isfinite(new.prediction)&np.isfinite(new.actual)]
        intervals.extend(interval_results(endpoints,cal[target],target))
    mid_rows=[]
    for label in ("V1","seçim"):
        paired,score_by_policy=pair(history["minimum"][label],history["maximum"][label],policy)
        tables("cift_"+("v1" if label=="V1" else "secim"),paired)
        for target,scores in score_by_policy.items():
            for variant,metrics in scores.items():
                mid_rows.append(dict(model=label,target=target,policy=variant,negative=int(paired.negative.sum()),
                                      inverted=int(paired.inverted.sum()),**metrics))
        if label=="seçim":
            midpoint=paired.assign(actual=paired.actual_midpoint,
                prediction=paired.predicted_midpoint if policy=="raw" else paired.corrected_midpoint)
            intervals.extend(interval_results(midpoint,calmid,"midpoint"))
    for name,rows in (("tarihsel_test",raw_results),("vadeler",horizon_rows),("urunler",product_rows),
                      ("kategoriler",category_rows),("tarihsel_baseline",base_rows),("araliklar",intervals),
                      ("orta_fiyat",mid_rows),("model_paketleri",exports)):
        tables(name,rows)
    tables("fit_kaydi",LEDGER)
    return raw_results, exports


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--trials",type=int,default=2)
    options=parser.parse_args()
    if not 1<=options.trials<=10:
        raise ValueError("Her algoritma ve hedef için en çok 10 trial")
    started=monotonic()
    wall_start=datetime.now(timezone.utc)
    for folder in (RUNS,REPORT,CONFIGS,MODELS,PLOTS):
        folder.mkdir(parents=True,exist_ok=True)
    with serial_lock(OUTPUT):
        for status in sorted(RUNS.glob("*/status.json")):
            prior=load(status)
            if prior["status"] not in {"FAILED","RUNNING"}:
                continue
            key=prior["identity"]
            LEDGER.append(dict(target=key["target"],candidate=key["candidate"]["name"],fold=key["fold"]["name"],
                stage=key["stage"],status="FAILED" if prior["status"]=="FAILED" else "INTERRUPTED",
                error=prior.get("error","Süreç kontrollü yeniden başlatma sırasında durdu"),experiment_id=prior["experiment_id"]))
        first_start=WORK/"first_started.json"
        if first_start.exists():
            wall_start=datetime.fromisoformat(load(first_start)["started_at"])
        else:
            atomic_json(first_start,{"started_at":wall_start.isoformat()})
        sources=protect()
        data,old_cv,old_val=load_inputs()
        log(f"Veri denetimi geçti, {sources} korunan girdi.")
        references={}
        candidates={target:{} for target in TARGETS}
        descriptors_by_target={}
        trials, optional=[] , []
        for target in TARGETS:
            ref, references[target]=development_baseline(old_cv[target],data[target]["item"]["cv_selection_cutoff"])
            descriptors_by_target[target]=descriptors(target,data[target],ref)
        atomic_json(CONFIGS/"residual_baseline.json",references)
        atomic_json(CONFIGS/"pretest_config.json",dict(algorithms=descriptors_by_target,dates=DATE_POLICY,
                    primary="equal_horizon_macro_mae",seed=42,trials_per_target_algorithm=options.trials))
        # Both targets enter each mandatory stage before the next stage.
        for index in range(8):
            for target in TARGETS:
                candidate=descriptors_by_target[target][index]
                result=fit_cv(target,data[target],candidate)
                if result is None and candidate["device"]!="cpu":
                    retry=candidate | {"device":"cpu","name":candidate["name"]+"-cpu"}
                    log("Kayıtlı GPU hatasından sonra CPU alternatifi")
                    result=fit_cv(target,data[target],retry)
                if result:
                    candidates[target][result[0]["name"]]=result
        for target in TARGETS:
            try:
                tuned,status,rows=tune(target,data[target],candidates[target],old_cv[target],started+85*60,options.trials)
                candidates[target].update({result[0]["name"]:result for result in tuned})
                trials.extend(rows)
                optional.append(dict(stage="V2.5",target=target,**status))
                if trials:
                    tables("optuna_trials",trials)
            except Exception as exc:
                optional.append(dict(stage="V2.5",target=target,status="failed",reason=str(exc)))
                log(f"Optuna başarısız: {exc}")
        optional.append(dict(stage="V2.6",status="skipped",
                             reason="Aylık E3 mevcut izin kaydında koşullu. Dış kaynakların tarihsel yayın erişimi bağımsız doğrulanmış değil."))
        if monotonic()<started+80*60:
            for target in TARGETS:
                scored,_=cv_rank(data[target],candidates[target],old_cv[target])
                winner=min(candidates[target],key=lambda name:scored[name]["primary"])
                original=candidates[target][winner]
                counts=[m["early_stopping"].get("iterations") for m in original[2]]
                counts=[n for n in counts if n]
                weighted=original[0] | dict(stage="V2.7",name=f"V2.7-{original[0]['algorithm']}",decay=True,
                                            fixed=int(np.median(counts)) if counts else None)
                out=fit_cv(target,data[target],weighted)
                if out:
                    candidates[target][weighted["name"]]=out
                optional.append(dict(stage="V2.7",target=target,status="completed" if out else "failed"))
        else:
            optional.append(dict(stage="V2.7",status="skipped",reason="Nihai aşamalar için zaman ayrıldı"))
        optional.append(dict(stage="V2.8",status="skipped",reason="V2.5 hedef temsilini ve optimizasyonu birleştiriyor. Tekrar üretmeyen ek aday için bütçe ayrılmadı."))
        tables("deney_durumlari",optional)
        selections=freeze_models(data,old_cv,old_val,candidates)
        log("İki hedefin seçimi ve SHA-256 özetleri sabitlendi.")
        result,exports=historical(data,selections)
        assert protect()==sources
        metadata=dict(started_at=wall_start.isoformat(),finished_at=datetime.now(timezone.utc).isoformat(),
                      seconds=(datetime.now(timezone.utc)-wall_start).total_seconds(),completed_fits=sum(x["status"]=="COMPLETED" for x in LEDGER),
                      native_fits=sum(x.get("native_fits",0) for x in LEDGER),protected_sources=sources,
                      selections={t:selections[t][0] for t in TARGETS},exports=exports)
        write_json(REPORT/"completed.json",metadata)
        log("V2 BİTTİ")


if __name__=="__main__":
    main()
