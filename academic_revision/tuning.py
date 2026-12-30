"""Optuna vocabulary; numerical bounds are supplied by the accepted plan."""
ALLOWED = {
    "ridge": {"alpha"},
    "logistic": {"C", "class_weight"},
    "random_forest": {"n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight"},
    "extra_trees": {"n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight"},
    "xgboost": {"learning_rate", "max_depth", "n_estimators", "subsample", "reg_alpha", "reg_lambda"},
    "lightgbm": {"num_leaves", "learning_rate", "max_depth", "min_child_samples", "class_weight"},
    "catboost": {"depth", "learning_rate", "iterations", "l2_leaf_reg", "class_weights"},
    "linear_svr": {"C", "epsilon", "loss"},
    "linear_svc": {"C", "class_weight"},
    "mlp": {"hidden", "lr", "dropout", "weight_decay", "batch_size"},
    "lstm": {"hidden", "layers", "sequence_length", "lr", "dropout", "weight_decay", "batch_size"},
}

def suggestions(trial, name, spaces):
    if not spaces or not spaces.keys() <= ALLOWED.get(name, set()):
        raise ValueError("Unexpected or missing search space")
    values = {}
    for key, entry in spaces.items():
        kind, options = entry["kind"], entry["options"]
        if kind == "categorical":
            values[key] = trial.suggest_categorical(key, options)
        elif kind == "int":
            values[key] = trial.suggest_int(key, *options, log=entry.get("log", False))
        elif kind == "float":
            values[key] = trial.suggest_float(key, *options, log=entry.get("log", False))
        else:
            raise ValueError(f"Unsupported distribution {kind}")
    return values
