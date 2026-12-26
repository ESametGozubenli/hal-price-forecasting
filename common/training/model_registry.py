"""Model registry for both prediction tasks."""
from importlib import import_module
from inspect import signature

REGISTRY = {
    "regression": {
        "linear":("sklearn.linear_model","LinearRegression"),
        "random_forest":("sklearn.ensemble","RandomForestRegressor"),
        "extra_trees":("sklearn.ensemble","ExtraTreesRegressor"),
        "xgboost":("xgboost","XGBRegressor"),
        "lightgbm":("lightgbm","LGBMRegressor"),
        "catboost":("catboost","CatBoostRegressor"),
    },
    "classification": {
        "logistic":("sklearn.linear_model","LogisticRegression"),
        "random_forest":("sklearn.ensemble","RandomForestClassifier"),
        "extra_trees":("sklearn.ensemble","ExtraTreesClassifier"),
        "xgboost":("xgboost","XGBClassifier"),
        "lightgbm":("lightgbm","LGBMClassifier"),
        "catboost":("catboost","CatBoostClassifier"),
    },
}


def create_model(task_type, model_name, model_config=None, *, random_state=42,n_jobs=1,categorical=(),device="cpu"):
    key = REGISTRY.get(task_type,{}).get(model_name)
    if key is None:
        raise ValueError(f"Geçersiz görev veya algoritma: {task_type}/{model_name}")
    if type(n_jobs) is not int or n_jobs<1 or type(random_state) is not int or not 0<=random_state<2**32:
        raise ValueError("Geçersiz işlemci veya tohum ayarı")
    if device not in {"cpu","cuda:0"} or (device!="cpu" and model_name not in {"xgboost","catboost"}):
        raise ValueError("Desteklenmeyen cihaz")
    module,name = key
    cls = getattr(import_module(module),name)
    params = dict(model_config or {})
    controlled = {"n_jobs","thread_count","num_threads","nthread","random_state","random_seed","seed","device",
                  "device_type","task_type","gpu_id","devices","gpu_device_id","gpu_platform_id",
                  "tree_method","predictor","zero_as_missing","missing","cat_features","allow_writing_files"}
    if controlled & params.keys():
        raise ValueError(f"Kaynak ve eksik değer ayarları altyapı tarafından yönetilir: {sorted(controlled & params.keys())}")
    # Native backends accept extra keyword parameters. Keep their public defaults and
    # CatBoost's explicitly declared options as the supported configuration vocabulary.
    valid = set(cls().get_params()) | set(signature(cls).parameters)
    if model_name == "xgboost":
        valid |= set(signature(import_module("xgboost").XGBModel).parameters)
    if model_name == "lightgbm":
        valid |= {"feature_fraction","bagging_fraction","bagging_freq","lambda_l1","lambda_l2",
                  "min_data_in_leaf","max_bin","verbosity","deterministic","force_col_wise"}
    if model_name in {"lightgbm","xgboost"}:
        valid |= {"num_class","metric","max_bin"}
    unknown = params.keys() - valid
    if unknown:
        raise ValueError(f"Bilinmeyen model parametreleri: {sorted(unknown)}")
    if model_name == "catboost":
        params.update(task_type="GPU" if device=="cuda:0" else "CPU",random_seed=random_state,thread_count=n_jobs,
                      cat_features=list(categorical),allow_writing_files=False)
        if device=="cuda:0":
            params["devices"]="0"
        params.setdefault("verbose",False)
    else:
        accepted = cls().get_params()
        if "random_state" in accepted:
            params["random_state"] = random_state
        if "n_jobs" in accepted and model_name != "logistic":
            params["n_jobs"] = n_jobs
        if model_name == "lightgbm":
            params.update(zero_as_missing=False,device_type="cpu")
            params.setdefault("verbosity",-1)
        if model_name == "xgboost":
            params.update(device=device,tree_method="hist")
    return cls(**params)
