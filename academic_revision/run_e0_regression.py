"""Detached E0 regression CV worker for the accepted 17.1 academic contract."""
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace
import warnings

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from accept_e0 import BASE, HOME, WORK, require
from operations import atomic_json, identity
from stage_a import ALGORITHMS, PROJECT, create, preprocess, score, sha
from common.training.checkpoints import Journal
from common.training.hyperparameters import settings
from common.training.early_stopping import ITERATIONS, choose_iterations, inner_split
from common.data.dataset import DatasetSchema, select_features
from common.utils.training_resources import check_budget, monitor, snapshot
from common.evaluation.metrics import grouped_metrics

sys.path.insert(0, str(BASE))
from load_model_data import model_batches

STATUS = WORK / "training_progress.json"
SCHEMA = json.loads((BASE / "feature_schema.json").read_text())["resolutions"]
FIT = json.loads((BASE / "fit_config.json").read_text())
PROFILES = json.loads((PROJECT / "configs/model_hyperparameters.json").read_text())
DEVICE = {"xgboost":"cuda:0", "catboost":"cuda:0", "mlp":"cuda:0", "lstm":"cuda:0"}
VERSION_NAMES = ("scikit-learn","pandas","numpy","pyarrow","xgboost","lightgbm","catboost","torch")
SEED = 42
KEY = ["series_id","forecast_origin","horizon"]
CODE = {name: sha(HOME/name) for name in
        ("stage_a.py","accept_e0.py","run_e0_regression.py","neural.py","sequence_e0.py")}
RANGES = {"monthly": 12, "weekly": 8, "daily": 30}

def now():
    return datetime.now(timezone.utc).isoformat()

def plan(acceptance):
    result = []
    versions = {name:version(name) for name in VERSION_NAMES}
    for resolution in ("monthly","daily","weekly"):
        for fold in range(1,4):
            for target in ("minimum","maximum"):
                for algorithm in ALGORITHMS["regression"]:
                    profile = (settings("regression",algorithm,device=DEVICE.get(algorithm,"cpu"))
                               if algorithm in PROFILES["models"] else {})
                    params = profile.get("model_params", {}).copy()
                    if algorithm in {"xgboost","lightgbm","catboost"}:
                        params[{"xgboost":"n_estimators","lightgbm":"n_estimators","catboost":"iterations"}[algorithm]] = 300
                    if algorithm in {"random_forest","extra_trees"}:
                        params.update(n_estimators=150,max_depth=16,max_features=.7,min_samples_leaf=10,min_samples_split=20)
                        if algorithm == "random_forest":
                            params.update(max_samples=.7)
                    if algorithm in {"mlp","lstm"}:
                        params.update(hidden=[64],epochs=20,patience=4,batch_size=512)
                    spec = SCHEMA[resolution]
                    combined = {name:acceptance["canonical_hashes"][name] for name in
                                (spec["history_file"],spec["target_file"])}
                    item = {"task":f"{resolution}/{target}", "resolution":resolution, "target":target,
                            "algorithm":algorithm,"fold":fold,"data_sha256":combined,
                            "feature_group":"E0","feature_sha256":acceptance["canonical_hashes"]["feature_schema.json"],
                            "transform":"direct","approach":"global_direct","parameters":params,
                            "preprocessing":profile.get("preprocessing",{}),
                            "n_jobs":profile.get("n_jobs",1),
                            "fit_cutoff":FIT[resolution][f"cv_fold_{fold}"]["model_fit_date"],
                            "split_sha256":acceptance["canonical_hashes"]["split_config.json"],
                            "seed":SEED,"device":DEVICE.get(algorithm,"cpu"),
                            "preprocessing_sha256":sha(PROJECT/"common/preprocessing/pipeline_factory.py"),
                            "code_sha256":CODE,"versions":versions}
                    result.append(item)
    return result

@lru_cache(maxsize=1)
def frames(resolution, fold):
    result = []
    for split in ("train","validation"):
        batches = list(model_batches(BASE,resolution,"E0",split=split,fold=fold))
        require(batches, f"No {split} rows")
        X, y, meta = [pd.concat(parts,ignore_index=True) for parts in zip(*batches)]
        require(list(X) == SCHEMA[resolution]["base_X"] and not meta.duplicated(KEY).any(), "Invalid canonical join")
        if split == "train":
            require(meta.target_available_at.le(pd.Timestamp(FIT[resolution][f"cv_fold_{fold}"]["model_fit_date"])).all(),
                    "Late training label")
        result.append((X,y,meta))
    return result

def clean_json(value):
    if isinstance(value,dict):
        return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value,np.generic):
        return clean_json(value.item())
    if isinstance(value,float) and not math.isfinite(value):
        return None
    return value

def summarize(frame, resolution):
    payload = {"full":score(frame,"regression",resolution),
               "selection":score(frame.loc[frame.selection_available],"regression",resolution)}
    for name in ("naive","seasonal_naive"):
        together = frame.loc[frame[name].notna() & np.isfinite(frame[name])]
        if resolution == "daily":
            counts = together.groupby(["series_id","forecast_origin"]).horizon.transform("size")
            together = together.loc[counts.ge(4)]
        payload[name] = {"coverage":len(together)/len(frame)}
        if not together.empty:
            payload[name].update(model=score(together,"regression",resolution),
                                 baseline=score(together.assign(prediction=together[name]),"regression",resolution))
    return payload

@lru_cache(maxsize=3)
def adapter_sha(path):
    return sha(path)

def reuse_candidate(job, train, evaluation, target, archive):
    """Requires traceable row membership, matching recorded recipe and hashed OOF."""
    candidate = archive.get((job["resolution"],job["target"],job["algorithm"],job["fold"]))
    if candidate is None:
        return None, "No completed archive candidate"
    artifact = Path(candidate["artifact"])
    attempt = artifact.parent
    status = json.loads((attempt.parent/"status.json").read_text(encoding="utf-8"))
    old = json.loads(artifact.read_text(encoding="utf-8"))
    if status.get("attempt") != attempt.name or status.get("status") != "COMPLETED":
        return None, "Archive attempt is not the committed result"
    if any(not (attempt/name).is_file() or sha(attempt/name) != status["files"].get(name)
           for name in ("metadata.json","predictions.csv","fold_result.json")):
        return None, "Archive artifact hash differs"
    if list(train[0]) != old["feature_order"] or old["fit_cutoff"] != job["fit_cutoff"]:
        return None, "Feature ordering or fit cutoff differs"
    if old.get("device_actual") != job["device"] or old.get("random_state") != SEED:
        return None, "Device or seed differs"
    if old.get("training_rows") != len(train[0]) or old.get("evaluation_rows") != len(evaluation[0]):
        return None, "Training or evaluation population differs"
    settings_record = status["identity"]["settings"]
    if (settings_record.get("model_params") != job["parameters"] or
            settings_record.get("preprocessing",{}) != job["preprocessing"] or settings_record.get("pilot") or
            settings_record.get("n_jobs") != job["n_jobs"]):
        return None, "Requested algorithm/preprocessing recipe differs"
    for key in ("scikit-learn","pandas","numpy"):
        if old["versions"].get(key) != job["versions"][key]:
            return None, "Preprocessing environment differs"
    if job["algorithm"] in ITERATIONS and old.get("early_stopping",{}).get("status") not in {
            "tuned_on_inner_training","unsafe_inner_split","empty_inner_feature"}:
        return None, "Archived chronological early-stopping provenance is insufficient"
    source = PROJECT/"data/regression/burak_17_1/adapter"/(job["resolution"]+".parquet")
    if adapter_sha(source) != old.get("source_sha256"):
        return None, "Original fit source hash differs"
    old_schema = DatasetSchema(**old["schema"])
    member = old_schema.membership_columns[f"fold_{job['fold']}"]
    columns = list(dict.fromkeys([*old_schema.features,old_schema.origin,old_schema.available,target,member]))
    prior = pd.read_parquet(source,columns=columns,filters=[
        (member,"==","train"),(old_schema.available,"<=",pd.Timestamp(job["fit_cutoff"]))])
    # The adapter only retained eligible targets. Compare current canonical rows directly.
    prior = prior.loc[prior[target].notna()]
    prior = prior.rename(columns={old_schema.origin:"forecast_origin"}).set_index(KEY)
    expected_keys = pd.MultiIndex.from_frame(train[2][KEY])
    if not prior.index.is_unique or len(prior)!=len(expected_keys) or not expected_keys.isin(prior.index).all():
        return None, "Legacy training membership differs from canonical training keys"
    prior = prior.reindex(expected_keys).reset_index()
    if not np.array_equal(prior[target],train[1][target],equal_nan=True):
        return None, "Training target differs from archived source"
    for col in train[0]:
        current, previous = train[0][col],prior[col]
        if pd.api.types.is_numeric_dtype(current):
            same = np.array_equal(current.to_numpy(dtype=float),previous.to_numpy(dtype=float),equal_nan=True)
        else:
            same = current.astype("string").fillna("<NA>").eq(previous.astype("string").fillna("<NA>")).all()
        if not same:
            return None, "Archived training feature differs: "+col
    predictions = pd.read_csv(attempt/"predictions.csv",parse_dates=["reference_date"]).rename(columns={"reference_date":"forecast_origin"})
    expected = evaluation[2][KEY].assign(actual=evaluation[1][target])
    aligned = expected.merge(predictions[KEY+["actual","prediction"]],on=KEY,suffixes=("","_archive"),validate="one_to_one")
    if len(aligned) != len(expected) or not np.allclose(aligned.actual,aligned.actual_archive) or not np.isfinite(aligned.prediction).all():
        return None, "OOF keys, target or prediction integrity mismatch"
    return aligned.prediction.to_numpy(), None

def train_neural(job, X, y, meta, Xv, yv, metav, directory):
    import torch
    from torch.utils.data import DataLoader
    from neural import TabularRows
    from neural import Neural
    resolution, algorithm = job["resolution"],job["algorithm"]
    dates = meta.target_end_date
    inner_start = dates.max() - pd.Timedelta(days=max(7, int((dates.max()-dates.min()).days*.10)))
    inner_eval = meta.target_start_date.ge(inner_start)
    inner_origin = meta.loc[inner_eval,"forecast_origin"].min()
    inner_train = dates.lt(inner_start) & meta.target_available_at.le(inner_origin)
    require(inner_train.any() and inner_eval.any(), "Purged chronological neural inner split empty")
    params = job["parameters"]
    generator = torch.Generator().manual_seed(SEED)
    if algorithm == "mlp":
        contract = feature_contract(resolution)
        pre = preprocess("regression","mlp",contract)
        train = TabularRows(pre.fit_transform(X.loc[inner_train]),y.loc[inner_train])
        inner = TabularRows(pre.transform(X.loc[inner_eval]),y.loc[inner_eval])
        outer = TabularRows(pre.transform(Xv),yv)
        config = {"input_size":train.features.shape[1]}
    else:
        from sequence_e0 import sequence_data
        train, inner, outer, pre, config = sequence_data(
            resolution, X, y, meta, inner_train, inner_eval, Xv, yv, metav)
    batch = params["batch_size"]
    loaders = [DataLoader(d,batch_size=batch,shuffle=(i==0),generator=generator,num_workers=0)
               for i,d in enumerate((train,inner,outer))]
    model = Neural("regression",algorithm,device=job["device"],seed=SEED,
                   mixed_precision=(algorithm=="lstm" and job["device"]=="cuda:0"),**config,**params)
    start = perf_counter()
    model.fit(loaders[0],loaders[1])
    chosen_epochs = model.best_epoch_
    del model,loaders,train,inner,outer
    if algorithm == "mlp":
        pre = preprocess("regression","mlp",contract)
        full = TabularRows(pre.fit_transform(X),y)
        outer = TabularRows(pre.transform(Xv),yv)
        config = {"input_size":full.features.shape[1]}
    else:
        from sequence_e0 import history_index, LazyWindows
        groups,pre = history_index(resolution,meta)
        full = LazyWindows(groups,pre,X,meta,y,resolution)
        outer = LazyWindows(groups,pre,Xv,metav,yv,resolution)
    model = Neural("regression",algorithm,device=job["device"],seed=SEED,
                   mixed_precision=(algorithm=="lstm" and job["device"]=="cuda:0"),**config,**params)
    full_loader = DataLoader(full,batch_size=batch,shuffle=True,generator=generator,num_workers=0)
    model.refit_epochs(full_loader,chosen_epochs)
    seconds = perf_counter()-start
    start = perf_counter()
    prediction = model.predict(DataLoader(outer,batch_size=batch,num_workers=0))["prediction"]
    predicted_in = perf_counter()-start
    model.save(directory/"weights.pt")
    joblib.dump(pre,directory/"preprocessing.joblib",compress=3)
    return prediction, seconds, predicted_in, config["input_size"], str(next(model.model.parameters()).device), chosen_epochs

def feature_contract(resolution):
    spec = SCHEMA[resolution]
    return SimpleNamespace(categorical=spec["categorical"],
                           numeric=[name for name in spec["base_X"] if name not in spec["categorical"]])

def fit_one(job, journal, archive):
    from sklearn.pipeline import Pipeline
    resolution, target, name, fold = [job[k] for k in ("resolution","target","algorithm","fold")]
    directory = journal.start()
    directory.mkdir()
    target_col = SCHEMA[resolution]["training_Y"][target=="maximum"]
    early = None
    check_budget(snapshot(WORK,gpu=job["device"]!="cpu"),PROFILES["resources"],job["device"])
    (X,y,meta),(Xv,yv,metav) = frames(resolution,fold)
    y,yv = y[target_col],yv[target_col]
    reused, reason = reuse_candidate(job,(X,y.to_frame(),meta),(Xv,yv.to_frame(),metav),target_col,archive)
    observed_warnings = []
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=4), monitor(job["device"]!="cpu") as usage:
        warnings.simplefilter("always")
        if reused is not None:
            predictions, seconds, predict_seconds, width, actual = reused, None, None, None, job["device"]
        elif name in {"mlp","lstm"}:
            predictions, seconds, predict_seconds, width, actual, epochs = train_neural(job,X,y,meta,Xv,yv,metav,directory)
            early = {"status":"inner_then_full_refit","epochs":epochs}
        else:
            contract = feature_contract(resolution)
            pre = preprocess("regression",name,contract)
            if name == "linear":
                from common.preprocessing.pipeline_factory import build_preprocessing_pipeline
                pre = build_preprocessing_pipeline("regression",name,contract,{"scale_numeric":True})
            params = job["parameters"].copy()
            def make_model():
                m = create("regression",name,params,device=job["device"],categorical=contract.categorical)
                if name in {"random_forest","extra_trees","lightgbm","xgboost","linear"}:
                    m.set_params(n_jobs=job["n_jobs"])
                if name == "catboost":
                    m.set_params(thread_count=job["n_jobs"])
                return m
            start = perf_counter()
            if name in ITERATIONS:
                schema = DatasetSchema(resolution=resolution,task="regression",target="__y__",
                       numeric=tuple(contract.numeric),categorical=tuple(contract.categorical),
                       origin="forecast_origin",start="target_start_date",end="target_end_date",
                       available="target_available_at",feature_order=tuple(X.columns),
                       monthly_origin_policy="include_origin_month_on_first_day")
                joined = X.assign(forecast_origin=meta.forecast_origin,target_start_date=meta.target_start_date,
                                  target_end_date=meta.target_end_date,target_available_at=meta.target_available_at,
                                  __y__=y)
                inner = inner_split(joined,schema,"horizon" if resolution=="monthly" else "full",job["fit_cutoff"])
                count, early = choose_iterations(name,inner,schema,preprocess("regression",name,contract),
                                                   make_model,PROFILES["early_stopping"]["patience"],300)
                params[ITERATIONS[name]]=count
                del joined,inner
            model = make_model()
            matrix = pre.fit_transform(X,y)
            width = matrix.shape[1]
            model.fit(matrix,y)
            del matrix
            seconds = perf_counter()-start
            pipeline = Pipeline([("preprocessing",pre),("model",model)])
            start = perf_counter()
            predictions = np.asarray(pipeline.predict(Xv)).reshape(-1)
            predict_seconds = perf_counter()-start
            actual = job["device"]
            if name == "xgboost":
                actual = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
                require(actual == job["device"], "XGBoost GPU silently changed")
            if name == "catboost":
                actual = "cuda:0" if model.get_param("task_type")=="GPU" else "cpu"
                require(actual == job["device"], "CatBoost device differs")
            joblib.dump(pipeline,directory/"pipeline.joblib",compress=3)
        observed_warnings.extend(sorted({str(item.message) for item in caught})[:20])
    require(len(predictions)==len(metav) and np.isfinite(predictions).all(), "Invalid predictions")
    kind = "min" if target=="minimum" else "max"
    output = metav[KEY+["target_start_date","target_end_date","target_available_at"]].copy()
    output = output.assign(actual=yv,prediction=predictions,category=Xv.category,
                           observed_horizon_mask=True,
                           selection_available=metav.target_available_at.le(pd.Timestamp(FIT[resolution]["final_validation"]["model_fit_date"])),
                           naive=metav["baseline_recent_"+kind],
                           seasonal_naive=(Xv if "baseline_seasonal_"+kind in Xv else metav)["baseline_seasonal_"+kind])
    metrics = summarize(output,resolution)
    output.to_csv(directory/"predictions.csv",index=False,encoding="utf-8")
    pd.DataFrame(grouped_metrics(output,["series_id","category","horizon"],"regression")).to_csv(
        directory/"grouped_metrics.csv",index=False)
    atomic_json(directory/"metadata.json",clean_json({"metrics":metrics,"actual_device":actual,"early_stopping":early,
                "fit_seconds":seconds,"prediction_seconds":predict_seconds,"post_encoding_width":width,
                "input_width":X.shape[1],"training_rows":len(X),"evaluation_rows":len(Xv),
                "selection_rows":int(output.selection_available.sum()),"warnings":observed_warnings,
                "resources":usage,"archive_reason":reason,"reused":reused is not None,**job}))
    atomic_json(directory/"fold_result.json",{"run_id":journal.key,"verified":True})
    journal.complete(directory)
    return seconds, reused is not None, reason

def worker():
    import msvcrt
    acceptance = json.loads((WORK/"acceptance.json").read_text())
    require(acceptance["status"]=="PASS","Data acceptance must pass before any fit")
    for name,digest in acceptance["canonical_hashes"].items():
        require(sha(BASE/name)==digest, "Canonical input changed")
    with (WORK/"run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        return run(acceptance)

def run(acceptance):
    jobs = plan(acceptance)
    queue = WORK/"experiment_queue.json"
    if queue.exists():
        require(json.loads(queue.read_text())==jobs,"Frozen queue does not match code/data/environment")
    else:
        atomic_json(queue,jobs)
    archive = {(r["resolution"],r["target"],r["algorithm"],int(r["fold"][-1])):r for r in
               json.loads((HOME/"evidence/reuse.json").read_text(encoding="utf-8"))
               if r["task"]=="regression" and r["category"]=="VERIFY_AFTER_DELIVERY"}
    state = {"pid":os.getpid(),"started":now(),"state":"RUNNING","planned":len(jobs),
             "current":None,"completed":0,"reused":0,"failed":0,"blocked":0,"metrics":{}}
    stop = Event()
    def publish():
        atomic_json(STATUS,state | {"heartbeat":now()})
    def pulse():
        while not stop.wait(15):
            publish()
    publish()
    thread = Thread(target=pulse,daemon=True)
    thread.start()
    try:
        summaries = []
        for job in jobs:
            if (WORK/"stop.request").exists():
                state["state"]="INTERRUPTED"
                break
            journal = Journal(WORK/"fits",job)
            previous = journal.completed()
            if previous:
                state["completed"]+=1
                stored = json.loads((previous/"metadata.json").read_text(encoding="utf-8"))
                state["reused"]+=int(stored["reused"])
                summaries.append(stored)
                continue
            if journal.status.exists():
                old=json.loads(journal.status.read_text())
                if old["status"]=="RUNNING":
                    journal.write("INTERRUPTED",previous_attempt=old.get("attempt"))
            state["current"] = {k:job[k] for k in ("algorithm","task","fold","device")}
            publish()
            print(now(),"START",state["current"],flush=True)
            try:
                if job["algorithm"]=="lstm" and not (WORK/"sequence_acceptance.json").is_file():
                    journal.write("BLOCKED",reason="Awaiting real sequence preflight")
                    state["blocked"]+=1
                    continue
                elapsed,reused,reason = fit_one(job,journal,archive)
                state["completed"]+=1
                state["reused"]+=int(reused)
                result_path = journal.completed()
                summaries.append(json.loads((result_path/"metadata.json").read_text(encoding="utf-8")))
                summary = pd.DataFrame([{"task": x["task"],"algorithm":x["algorithm"],
                    "fold":x["fold"],"full_primary":x["metrics"]["full"]["primary"],
                    "selection_primary":x["metrics"]["selection"]["primary"],
                    "evaluation_rows":x["evaluation_rows"],"selection_rows":x["selection_rows"]}
                    for x in summaries])
                aggregate = summary.groupby(["task","algorithm"])[["full_primary","selection_primary",
                                                                   "evaluation_rows","selection_rows"]].agg(
                    ["mean","std","count"])
                temporary=WORK/"cv_summary.tmp"
                aggregate.to_csv(temporary)
                temporary.replace(WORK/"cv_summary.csv")
                print(now(),"DONE",state["current"],elapsed,reason,flush=True)
            except Exception as error:
                import traceback
                traceback.print_exc()
                journal.write("FAILED",error=str(error))
                state["failed"]+=1
                frames.cache_clear()
            finally:
                publish()
        if state["state"]=="RUNNING":
            state["state"]="COMPLETED" if state["completed"]==len(jobs) else "FINISHED_WITH_OPEN_FOLDS"
    finally:
        stop.set()
        thread.join()
        state["current"]=None
        publish()

if __name__=="__main__":
    action = sys.argv[1]
    WORK.mkdir(exist_ok=True)
    if action=="worker":
        worker()
    elif action in {"launch","resume"}:
        if action=="resume":
            (WORK/"stop.request").unlink(missing_ok=True)
        with (WORK/"run.log").open("ab") as log:
            process = subprocess.Popen([sys.executable,"-B",__file__,"worker"],cwd=HOME,
                       stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                       creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
        print(process.pid)
    elif action=="status":
        print(STATUS.read_text(encoding="utf-8"))
    elif action=="stop":
        (WORK/"stop.request").touch()
    else:
        raise ValueError("Expected launch, status, stop, or worker")
