"""Development analysis against accepted, already-scored prediction tables."""
import numpy as np
from sklearn.inspection import permutation_importance
from stage_a import comparison, score
from contracts import ANALYSIS_GROUPS, BASELINES

def slice_scores(frame, task, resolution):
    for key in ANALYSIS_GROUPS:
        if key in frame:
            for label, rows in frame.groupby(key, dropna=False, observed=True):
                yield {"slice": key, "value": label, **score(rows, task, resolution)}

def residuals(frame):
    return frame.assign(residual=frame.actual-frame.prediction,
                        absolute_error=(frame.actual-frame.prediction).abs())

def paired_gain(model_error, reference_error):
    if not np.isfinite([model_error, reference_error]).all() or reference_error <= 0:
        raise ValueError("Invalid reference error")
    return (reference_error-model_error)/reference_error

def compare_baseline(predictions, reference, *, keys, task, resolution, method):
    if method not in BASELINES[task]:
        raise ValueError("Unknown baseline")
    if "information_available_at" not in reference:
        raise ValueError("Baseline needs an availability timestamp")
    ready = reference.information_available_at.notna() & (
        reference.information_available_at <= reference.forecast_origin)
    paired, coverage = comparison(predictions, reference.loc[ready], keys)
    baseline = paired.assign(prediction=paired.prediction_other)
    return {"model": score(paired, task, resolution), "baseline": score(baseline, task, resolution),
            "coverage": coverage | {"baseline_late_or_unknown": int((~ready).sum())}}

def explain_sample(model, X, *, method, sample_size, seed, scoring=None, y=None, explainer_factory=None):
    if not 1 <= sample_size <= len(X):
        raise ValueError("Sample size must be explicitly bounded")
    indices = np.random.default_rng(seed).choice(len(X), size=sample_size, replace=False)
    sample = X.iloc[indices]
    if method == "permutation":
        if scoring is None or y is None:
            raise ValueError("Permutation requires a defined metric and observed outcomes")
        return permutation_importance(model, sample, np.asarray(y)[indices], scoring=scoring,
                                      n_repeats=5, random_state=seed, n_jobs=1)
    if method == "shap" and explainer_factory is not None:
        return explainer_factory(model)(sample)
    raise ValueError("Specify a model-appropriate SHAP explainer or permutation method")
