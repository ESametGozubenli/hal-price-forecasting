"""Pair the frozen min and max price deployments; retain their raw TL/kg outputs."""
import numpy as np
from common.training.selection import proposed_price_correction
from .forecast_schema import REGRESSION, clean, periods
from .task_execution import run_task


def _evaluate(package, features, batch):
    return np.asarray(package.predict(features), dtype=float).reshape(-1).tolist()


def pair_prices(low, high):
    low, high = clean(low), clean(high)
    if low is not None and high is not None:
        fixed = proposed_price_correction([low], [high]).iloc[0]
        return float(fixed.corrected_min), float(fixed.corrected_max), float(fixed.corrected_midpoint)
    return (None if low is None else max(low, 0),
            None if high is None else max(high, 0), None)


def compute(series, origin, resolution):
    low_id, high_id = REGRESSION[resolution]
    lows = run_task(series, origin, low_id, _evaluate)
    highs = run_task(series, origin, high_id, _evaluate)
    output = {}
    for sid in series:
        low, high = lows[sid], highs[sid]
        warnings = [v for v in [low.get("publication_warning") or high.get("publication_warning")] if v]
        targets = periods(origin, resolution)
        values_low = low.get("outputs", [None] * len(targets))
        values_high = high.get("outputs", [None] * len(targets))
        rows = []
        for target, a, b in zip(targets, values_low, values_high, strict=True):
            a, b = clean(a), clean(b)
            x, y, mid = pair_prices(a, b)
            lo_status = low["status"] if a is not None or low["status"] != "AVAILABLE" else "INFERENCE_ERROR"
            hi_status = high["status"] if b is not None or high["status"] != "AVAILABLE" else "INFERENCE_ERROR"
            rows.append({**target, "predicted_min": x, "predicted_max": y, "predicted_mid": mid,
                         "raw_predicted_min": a, "raw_predicted_max": b,
                         "min_status": lo_status, "max_status": hi_status,
                         "midpoint_status": "AVAILABLE" if mid is not None else "MISSING_PRICE_SIDE",
                         "correction_applied": x != a or y != b, "negative_clipped": bool((a is not None and a < 0) or (b is not None and b < 0)),
                         "min_max_reordered": a is not None and b is not None and max(a, 0) > max(b, 0),
                         "min_model_id": low_id, "max_model_id": high_id, "warnings": warnings})
        output[sid] = ({low_id: low, high_id: high}, rows)
    return output


def predict_daily(series_id, forecast_origin=None, snapshot_id=None):
    from .forecast_service import _single
    return _single(series_id, "daily", forecast_origin, snapshot_id)


def predict_weekly(series_id, forecast_origin=None, snapshot_id=None):
    from .forecast_service import _single
    return _single(series_id, "weekly", forecast_origin, snapshot_id)


def predict_monthly(series_id, forecast_origin=None, snapshot_id=None):
    from .forecast_service import _single
    return _single(series_id, "monthly", forecast_origin, snapshot_id)
