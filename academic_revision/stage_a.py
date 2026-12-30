"""Isolated Phase A adapters. No real-training CLI is exposed."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import sys
import time

PROJECT = Path(os.environ.get("HAL_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVC, LinearSVR
from common.training.model_registry import create_model, REGISTRY
from common.preprocessing.pipeline_factory import build_preprocessing_pipeline
from common.splitting.temporal import split_fold
from common.training.early_stopping import inner_split
from common.evaluation.metrics import classification_metrics, regression_metrics, matched_weekly

ALGORITHMS = {
    "regression": (*REGISTRY["regression"], "ridge", "linear_svr", "mlp", "lstm"),
    "classification": (*REGISTRY["classification"], "linear_svc", "mlp", "lstm"),
}
GROUPS = {
    "E0": (), "E-FX": ("usd", "eur"), "E-DIESEL": ("diesel",),
    "E-CPI": ("cpi",), "E-AGRI": ("agri",), "E3": ("usd", "eur", "diesel"),
    "E-COST": ("cpi", "agri"), "E-ALL": ("usd", "eur", "diesel", "cpi", "agri"),
    "E-WEATHER": ("weather",),
}

def create(task, name, params=None, *, device="cpu", seed=42, categorical=()):
    if name not in ALGORITHMS[task]:
        raise ValueError("Unregistered model")
    params = dict(params or {})
    if name in {"mlp", "lstm"}:
        from neural import Neural
        return Neural(task, name, device=device, seed=seed, **params)
    if name in {"ridge", "linear_svc", "linear_svr"}:
        if device != "cpu":
            raise ValueError("CPU algorithm")
        return {"ridge": Ridge, "linear_svc": LinearSVC, "linear_svr": LinearSVR}[name](
            random_state=seed, **params)
    if name == "lightgbm" and device in {"cuda:0", "opencl"}:
        model = create_model(task, name, params, random_state=seed)
        return model.set_params(device_type="cuda" if device == "cuda:0" else "gpu")
    return create_model(task, name, params, random_state=seed, categorical=categorical, device=device)

def preprocess(task, name, schema):
    if name in {"ridge", "linear_svc", "linear_svr", "mlp"}:
        return build_preprocessing_pipeline(task, "linear", schema, {"scale_numeric": True})
    return build_preprocessing_pipeline(task, name, schema)

def transform(y, mode="direct", ref=None, *, inverse=False):
    values = np.asarray(y, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite values")
    if mode == "direct":
        return values
    if mode in {"relative_log", "residual"}:
        reference = np.asarray(ref, dtype=float)
        if reference.shape != values.shape or not np.isfinite(reference).all() or (reference <= 0).any():
            raise ValueError("Invalid historical reference")
        if mode == "residual":
            return values + reference if inverse else values - reference
    elif mode == "log":
        reference = 1
    else:
        raise ValueError("Unknown transform")
    if inverse:
        with np.errstate(over="raise", invalid="raise"):
            return reference * np.exp(values)
    if (values <= 0).any():
        raise ValueError("Log target must be positive")
    return np.log(values / reference)

def direction(returns, threshold):
    # The adapter supplies percentage points. Edges are included in FLAT.
    values = np.asarray(returns, dtype=float)
    if threshold not in {3, 5} or not np.isfinite(values).all():
        raise ValueError("Invalid return values or task threshold")
    return np.where(values < -threshold, 0, np.where(values > threshold, 2, 1))

def direct_return(model, X_train, return_train, X_eval, threshold):
    """Under an accepted fold, learn returns directly and classify the prediction."""
    values = np.asarray(return_train, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Return training labels must be finite")
    model.fit(X_train, values)
    forecasts = np.asarray(model.predict(X_eval)).reshape(-1)
    return {"return_prediction": forecasts, "prediction": direction(forecasts, threshold)}

@dataclass
class TwoStage:
    movement: object
    sign: object

    def fit(self, X, y):
        values = np.asarray(y)
        if set(values) != {0, 1, 2}:
            raise ValueError("Fold must contain all three classes")
        active = values != 1
        self.movement.fit(X, active.astype(int))
        self.sign.fit(X[active], (values[active] == 2).astype(int))
        return self

    def predict(self, X):
        active = np.asarray(self.movement.predict(X)) == 1
        result = np.ones(len(active), dtype=int)
        if active.any():
            result[active] = 2 * np.asarray(self.sign.predict(X[active]), dtype=int)
        return result

def development_split(frame, schema, fold, policy, *, stage):
    if stage not in {"cv", "validation"}:
        raise ValueError("Selection cannot use retrospective outcomes")
    train, evaluation, audit = split_fold(frame, schema, fold, policy)
    return train, evaluation, inner_split(train, schema, policy, audit["fit_cutoff"]), audit

def fit_tabular(task, name, schema, train, evaluation, target, *, params=None,
                device="cpu", seed=42, mode="direct", reference=None, sample_weight=None):
    if name in {"lstm", "mlp"}:
        raise ValueError("Neural models need the chronological adapter")
    from sklearn.pipeline import Pipeline
    model = Pipeline([
        ("preprocessing", preprocess(task, name, schema)),
        ("model", create(task, name, params, seed=seed, device=device, categorical=schema.categorical)),
    ])
    args = {} if sample_weight is None else {"model__sample_weight": sample_weight}
    X = train.loc[:, list(schema.numeric) + list(schema.categorical)]
    test = evaluation.loc[:, X.columns]
    y = train[target]
    if task == "regression":
        y = transform(y, mode, None if reference is None else train[reference])
    start = time.perf_counter()
    model.fit(X, y, **args)
    seconds_fit = time.perf_counter() - start
    start = time.perf_counter()
    raw = np.asarray(model.predict(test)).reshape(-1)
    prediction = transform(raw, mode, None if reference is None else evaluation[reference], inverse=True) if task == "regression" else raw
    output = {"prediction": prediction}
    for interface in ("predict_proba", "decision_function"):
        if task == "classification" and hasattr(model, interface):
            output[interface] = getattr(model, interface)(test)
    if task == "classification":
        output["classes"] = np.asarray(model.classes_).tolist()
    return model, output, {"fit_seconds": seconds_fit, "predict_seconds": time.perf_counter() - start,
                           "device": device, "parameters": model["model"].get_params()}

def score(frame, task, resolution):
    if frame.empty:
        raise ValueError("No evaluation observations")
    groups = list(frame.groupby("horizon", observed=True)) if resolution in {"weekly", "monthly"} else []
    if task == "classification":
        scores = classification_metrics(frame.actual, frame.prediction)
        scores["balanced_accuracy"] = scores["macro_recall"]
        scores["primary"] = (float(np.mean([classification_metrics(g.actual, g.prediction)["macro_f1"]
                                             for _, g in groups])) if groups else scores["macro_f1"])
        return scores
    scores = regression_metrics(frame.actual, frame.prediction, frame.series_id)
    scores["bias"] = float((frame.prediction-frame.actual).mean())
    if resolution == "daily":
        weekly = matched_weekly(frame).query("observed_days >= 4")
        scores["primary"] = regression_metrics(weekly.actual, weekly.prediction, weekly.series_id)["macro_mae"]
    elif groups:
        scores["primary"] = float(np.mean([regression_metrics(g.actual, g.prediction, g.series_id)["macro_mae"]
                                           for _, g in groups]))
    else:
        raise ValueError("Unsupported resolution")
    if "reference_price" in frame:
        move = frame.loc[frame.reference_price.gt(0)]
        actual = 100 * (move.actual / move.reference_price - 1)
        predicted = 100 * (move.prediction / move.reference_price - 1)
        change = regression_metrics(actual, predicted)
        scores.update(change_r2=change["r2"], change_mae=change["mae"])
    return scores

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def comparison(left, right, keys):
    joined = left.merge(right, on=list(keys), how="inner", validate="one_to_one", suffixes=("", "_other"))
    eligible = joined[["actual", "actual_other", "prediction", "prediction_other"]].notna().all(axis=1)
    paired = joined.loc[eligible].copy()
    if not paired.actual.eq(paired.actual_other).all():
        raise ValueError("Different actual outcomes for a common key")
    return paired, {"left": len(left), "right": len(right), "common": len(paired)}

def prediction_table(examples, actual, output, experiment_id):
    from contracts import KEYS
    keys = [key for key in KEYS if key != "horizon" or key in examples]
    rows = examples.loc[:, keys].reset_index(drop=True).copy()
    if rows.duplicated(keys).any():
        raise ValueError("Prediction keys are not unique")
    rows["actual"] = np.asarray(actual)
    rows["prediction"] = np.asarray(output["prediction"]).reshape(-1)
    rows["experiment_id"] = experiment_id
    for kind in ("decision_function", "predict_proba"):
        if kind not in output:
            continue
        matrix = np.asarray(output[kind])
        labels = output["classes"]
        if matrix.ndim == 1 and len(labels) == 2 and kind == "decision_function":
            matrix = np.column_stack([-matrix, matrix])
        if matrix.shape != (len(rows), len(labels)):
            raise ValueError("Invalid class output shape")
        for index, label in enumerate(labels):
            rows[f"{kind}_{label}"] = matrix[:, index]
    return rows

def block_bootstrap(paired, *, block_days, horizon_days, repetitions, seed, metric):
    """Calendar blocking; callers must choose the block width before evaluation."""
    if block_days < horizon_days or horizon_days < 1 or repetitions < 1:
        raise ValueError("Block too short or invalid bootstrap settings")
    days = pd.to_datetime(paired.forecast_origin)
    block_ids = (days - days.min()).dt.days // block_days
    blocks = [group for _, group in paired.groupby(block_ids)]
    if len(blocks) < 2:
        raise ValueError("Fewer than two nonempty time blocks")
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(repetitions):
        sample = pd.concat([blocks[i].assign(_bootstrap_unit=j)
                            for j, i in enumerate(rng.integers(0, len(blocks), len(blocks)))])
        results.append(float(metric(sample)))
    if not np.isfinite(results).all():
        raise ValueError("Undefined bootstrap statistic")
    return {"blocks": len(blocks), "interval": np.quantile(results, [.025, .975]).tolist(),
            "block_days": block_days, "seed": seed, "repetitions": repetitions}
