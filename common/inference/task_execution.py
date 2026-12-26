"""Shared feature preparation and batch execution for supervised deployments."""
import logging
import pandas as pd
from . import integration_runtime as rt
from . import model_registry

logger = logging.getLogger(__name__)


def run_task(series, origin, model_id, evaluate):
    results = {}
    if origin is None:
        return {sid: {"status": "INVALID_FORECAST_ORIGIN", "reason": "İstanbul 00.00 kesimi gerekir."} for sid in series}
    ready = {}
    for sid in series:
        try:
            result = rt.build_inference_features(sid, origin, model_id)
        except Exception:
            logger.exception("Özellik üretimi başarısız, görev %s", model_id)
            result = {"status": "INFERENCE_ERROR", "reason": "Model girdileri hazırlanamadı."}
        results[sid] = {k: v for k, v in result.items() if k != "features"}
        if result["status"] == "AVAILABLE":
            ready[sid] = result
    if not ready:
        return results
    try:
        package = model_registry.package(model_id)
    except Exception:
        logger.exception("Model paketi yüklenemedi, görev %s", model_id)
        for sid in ready:
            results[sid].update(status="MODEL_UNAVAILABLE", reason="Model paketi yüklenemedi.")
        return results

    def execute(batch):
        frames = [v["features"] for v in batch.values()]
        x = pd.concat(frames, ignore_index=True)
        outputs = evaluate(package, x, batch)
        if len(outputs) != len(x):
            raise ValueError("Model çıktı uzunluğu")
        offset = 0
        for sid, row in batch.items():
            n = len(row["features"])
            results[sid]["outputs"] = outputs[offset:offset + n]
            offset += n

    try:
        execute(ready)
    except Exception:
        logger.exception("Toplu tahmin başarısız, görev %s", model_id)
        for sid, row in ready.items():
            try:
                if len(ready) == 1:
                    raise ValueError("Tek satırlı toplu tahmin başarısız")
                execute({sid: row})
            except Exception:
                logger.exception("Seri tahmini başarısız, görev %s", model_id)
                results[sid].update(status="INFERENCE_ERROR", reason="Model geçerli çıktı üretemedi.")
    return results
