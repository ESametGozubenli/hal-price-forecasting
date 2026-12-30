# Weekly execution adapter derived from the frozen E0 runner.
from run_e0_regression import (
    SCHEMA, SEED, FIT, PROFILES, WORK, KEY, DatasetSchema, ITERATIONS,
    choose_iterations, inner_split, feature_contract, check_budget, snapshot,
    create, preprocess, score, summarize, atomic_json, clean_json, monitor,
    threadpool_limits, perf_counter, frames, require, grouped_metrics,
    np, pd, joblib, warnings, json,
)
from weekly_acceleration import CACHE, matrices, workers
def train_neural(job, X, y, meta, Xv, yv, metav, directory):
    import torch
    from weekly_acceleration import make_loader as DataLoader
    from neural import TabularRows
    from weekly_acceleration import make_neural as Neural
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

def fit_one(job, journal, archived_prediction, reason):
    from sklearn.pipeline import Pipeline
    resolution, target, name, fold = [job[k] for k in ("resolution","target","algorithm","fold")]
    directory = journal.start()
    directory.mkdir()
    target_col = SCHEMA[resolution]["training_Y"][target=="maximum"]
    early = None
    check_budget(snapshot(WORK,gpu=job["device"]!="cpu"),PROFILES["resources"],job["device"])
    (X,y,meta),(Xv,yv,metav) = frames(resolution,fold)
    y,yv = y[target_col],yv[target_col]
    reused = archived_prediction
    prep_secs, cache_hit, actual_threads = None, False, job['n_jobs']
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
                    m.set_params(n_jobs=actual_threads)
                if name == "catboost":
                    m.set_params(thread_count=job["n_jobs"])
                return m
            actual_threads = workers(job, X)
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
            try:
                pre, matrix, prep_secs, cache_hit = matrices(job,pre,X,y,Xv)
            except (TypeError, AttributeError, ValueError):
                CACHE.entries.clear()
                prep_start = perf_counter()
                matrix = pre.fit_transform(X,y)
                prep_secs = perf_counter()-prep_start
                warnings.warn("Outer cache disabled for this attempt")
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
                "preprocessing_seconds":prep_secs,"cache_hit":cache_hit,"actual_threads":actual_threads,"input_width":X.shape[1],"training_rows":len(X),"evaluation_rows":len(Xv),
                "selection_rows":int(output.selection_available.sum()),"warnings":observed_warnings,
                "resources":usage,"archive_reason":reason,"reused":reused is not None,**job}))
    atomic_json(directory/"fold_result.json",{"run_id":journal.key,"verified":True})
    journal.complete(directory)
    return seconds, reused is not None, reason
