"""Run the frozen independent direction classifiers and their decision weights."""
import numpy as np
import pandas as pd
from classification.scripts.final_classification_inference import infer_loaded
from . import integration_runtime as rt
from .forecast_schema import CLASSIFICATION, LABELS, LABELS_TR, clean, iso, periods
from .task_execution import run_task


def _evaluate(loaded, features, batch):
    package, meta = loaded
    values = []
    for sid, row in batch.items():
        for t in row["targets"]:
            values.append({"series_id": sid, "reference_date": row["forecast_origin"], **t})
    ident = pd.DataFrame(values).rename(columns={"target_start": "target_start_date", "target_end": "target_end_date"})
    rows = pd.concat([ident, features.drop(columns=ident.columns, errors="ignore")], axis=1)
    result = infer_loaded(package, meta, rows, observed_through=rt.origin_ceiling(meta['resolution'])-pd.Timedelta(days=1),
                          history_verified=np.ones(len(rows), dtype=bool))
    order = meta["class_order"]
    if order != [0, 1, 2] or not result.validity.eq("valid").all():
        raise ValueError("Sınıflandırma çıktı sözleşmesi")
    weights = np.asarray(meta["weights"], dtype=float)
    output = []
    for prediction, probs in zip(result.prediction, result[["prob_0", "prob_1", "prob_2"]].to_numpy(), strict=True):
        if probs.min() < 0 or probs.max() > 1 or not np.isclose(probs.sum(), 1, atol=1e-6, rtol=0):
            raise ValueError("Geçersiz sınıf olasılığı")
        scores = probs * weights
        if prediction != order[int(scores.argmax())]:
            raise ValueError("Dondurulmuş sınıf kararı uyuşmuyor")
        output.append((int(prediction), {LABELS[k]: float(p) for k, p in zip(order, probs, strict=True)},
                       {LABELS[k]: float(p) for k, p in zip(order, scores, strict=True)}))
    return output


def compute(series, origin, mode):
    key = CLASSIFICATION[mode]
    states = run_task(series, origin, key, _evaluate)
    result = {}
    for sid, state in states.items():
        targets = periods(origin, mode)
        reference_end = iso(origin - pd.Timedelta(days=1)) if targets else None
        start = (origin - pd.offsets.MonthBegin(1) if mode == "monthly" else origin - pd.Timedelta(days=7)) if targets else None
        rows = []
        for target, value in zip(targets, state.get("outputs", [(None, None, None)] * len(targets)), strict=True):
            code, probs, scores = value
            rows.append({**target, "reference_start": iso(start) if start is not None else None,
                         "reference_end": reference_end, "reference_mid_price": clean(state.get("reference_mid_price")),
                         "predicted_class_id": code, "predicted_class": LABELS[code] if code is not None else None,
                         "predicted_class_label_tr": LABELS_TR[code] if code is not None else None,
                         "probabilities": probs, "weighted_decision_scores": scores,
                         "decision_policy_id": f"{key}:frozen-deployment-weights", "model_id": key,
                         "status": state["status"], "reason_code": None if code is not None else state["status"],
                         "warnings": [state["publication_warning"]] if state.get("publication_warning") else []})
        result[sid] = ({key: state}, rows)
    return result


def predict_short_term_direction(series_id, forecast_origin=None, snapshot_id=None):
    from .forecast_service import _single
    return _single(series_id, "short_term", forecast_origin, snapshot_id, direction=True)


def predict_weekly_direction(series_id, forecast_origin=None, snapshot_id=None):
    from .forecast_service import _single
    return _single(series_id, "weekly", forecast_origin, snapshot_id, direction=True)


def predict_monthly_direction(series_id, forecast_origin=None, snapshot_id=None):
    from .forecast_service import _single
    return _single(series_id, "monthly", forecast_origin, snapshot_id, direction=True)

