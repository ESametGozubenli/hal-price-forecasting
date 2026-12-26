"""Local product, history, availability and combined forecast service."""
from functools import lru_cache
import logging
import os
from pathlib import Path

import pandas as pd

from . import classification_engine as direction, regression_engine as prices, model_registry as registry
from . import integration_runtime as rt
from .clustering_service import get_product_cluster
from .forecast_cache import ForecastCache, key_for
from .forecast_schema import SCHEMA_VERSION, CLASSIFICATION, REGRESSION, RESOLUTIONS, clean, iso, now, origin_date

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _snapshot():
    if rt.snapshot is None:
        return None
    path, manifest = rt.snapshot
    return {k: manifest[k] for k in ("snapshot_id", "hal_start", "hal_end", "fx_start", "fx_end", "display_date", "policy")} | {
        "manifest_sha256": rt.sha(path / "manifest.json"), "live": False}


@lru_cache(maxsize=1)
def _versions():
    baseline=rt.ROOT/"configs/automation_baseline_identity.json"
    refs = {}
    for key, item in rt.inventory().items():
        path = rt.ROOT / item["path"]
        sums = path.parent / ("SHA256SUMS.txt" if item["kind"] == "classification" else "SHA256.json")
        refs[key] = {"pipeline": item["sha256"], "bundle": rt.sha(sums)}
    refs["fixed_cluster"] = rt.sha(rt.ROOT / "clustering/results/final/product_clusters.csv")
    base = Path(__file__).resolve().parent
    refs["feature_builder"] = {name: rt.sha(rt.ROOT / "common/inference" / name) for name in
                               ("integration_history.py", "inference_snapshot.py")}
    refs["feature_builder"]["integration_runtime.py"] = rt.sha(Path(rt.__file__))
    refs["classification_adapter"] = rt.sha(Path(registry.final_classification_inference.__file__))
    refs["service"] = {name: rt.sha(base / name) for name in ("forecast_schema.py", "regression_engine.py",
                       "classification_engine.py", "forecast_service.py", "task_execution.py", "clustering_service.py")}
    if baseline.is_file():
        identity=rt.read(baseline)
        protected=[*rt.inventory(),"fixed_cluster","classification_adapter"]
        if (_snapshot()["manifest_sha256"]==identity["manifest"]
            and all(refs.get(k)==identity["versions"].get(k) for k in protected)
            and refs["feature_builder"]["integration_history.py"]==identity["versions"]["feature_builder"]["integration_history.py"]):
            return identity["versions"]
    return refs


def _available_snapshot(snapshot_id):
    selected = _snapshot()
    return selected if selected and snapshot_id in (None, selected["snapshot_id"]) else None


def _origin_options(options):
    following = pd.Timestamp(_snapshot()["hal_end"]) + pd.Timedelta(days=1)
    settings=rt.snapshot[1].get("forecast_origins",{})
    defaults = {"daily": following, "weekly": following, "monthly": following.replace(day=1)}
    defaults.update({key:pd.Timestamp(value) for key,value in settings.items()})
    return {key: defaults[key] if options.get(key) is None else origin_date(options[key]) for key in RESOLUTIONS}


def _cache():
    default = rt.ROOT / "data/integration/forecast_cache" / _snapshot()["snapshot_id"] / "forecasts.sqlite3"
    return ForecastCache(Path(os.environ.get("HAL_FORECAST_CACHE", default)))


def _cache_key(series, origins, requested=None):
    return key_for({"series_id": series, "snapshot": _snapshot()["snapshot_id"], "manifest": _snapshot()["manifest_sha256"],
                    "models": _versions(), "schema": SCHEMA_VERSION, "origins": clean(origins),
                    "invalid": {k: str((requested or {}).get(k)) for k, v in origins.items() if v is None}})


def _state(row, output_count=None):
    fields = ("status", "reason", "forecast_origin", "model_training_cutoff", "last_observation_date", "fx_observation_date",
              "fx_available_date", "reference_observations", "reference_month", "publication_warning")
    result = clean({k: row.get(k) for k in fields})
    if output_count is not None:
        result["output_count"] = output_count
        if result["status"] == "AVAILABLE" and output_count == 0:
            result.update(status="INFERENCE_ERROR", reason="Model geçerli çıktı üretemedi.")
        elif result["status"] == "AVAILABLE" and output_count < len(row.get("outputs", ())):
            result.update(status="PARTIALLY_AVAILABLE", reason="Bazı ufuklarda çıktı geçersiz.")
    return result | {"reason_code": None if result["status"] == "AVAILABLE" else result["status"]}


def list_products(category=None):
    return clean(rt.list_products(category).to_dict("records"))


def get_product(series_id):
    return clean(rt.get_product(series_id)) if isinstance(series_id, str) else None


def get_product_history(series_id, start_date=None, end_date=None):
    if get_product(series_id) is None:
        return {"status": "UNKNOWN_SERIES", "series_id": series_id, "rows": []}
    lo = origin_date(start_date) if start_date is not None else pd.Timestamp(_snapshot()["hal_start"])
    hi = origin_date(end_date) if end_date is not None else pd.Timestamp(_snapshot()["hal_end"])
    if lo is None or hi is None or lo > hi:
        return {"status": "INVALID_DATE_RANGE", "series_id": series_id, "rows": []}
    f = rt.clean_history().loc[[series_id]]
    cols = ["date", "min_price", "max_price", "mid_price"]
    rows = f.loc[f.date.between(lo, hi), cols]
    return {"status": "AVAILABLE", "series_id": series_id, "unit": "TL/kg", "snapshot_id": _snapshot()["snapshot_id"],
            "missing_days": "NO_SYNTHETIC_ROWS", "rows": clean(rows.to_dict("records"))}


def _error(series_id, status):
    return {"schema_version": SCHEMA_VERSION, "status": status, "reason_code": status, "series_id": series_id,
            "product": None, "snapshot": _snapshot(), "forecast_origins": {}, "availability": {},
            "regression": {}, "classification": {}, "clustering": None, "data_quality": {}, "warnings": [],
            "generated_at": now(), "display_date": _snapshot()["display_date"] if _snapshot() else None, "models": {}}


def get_product_availability(series_id, origins=None):
    if get_product(series_id) is None:
        return _error(series_id, "UNKNOWN_SERIES")["status"], {}
    if _snapshot() is None:
        return "SNAPSHOT_UNAVAILABLE", {}
    schedule = _origin_options(origins or {})
    result = {}
    for key, meta in rt.inventory().items():
        resolution = "daily" if key == CLASSIFICATION["short_term"] else meta["schema"]["resolution"]
        origin = schedule[resolution]
        try:
            row = rt.build_inference_features(series_id, origin, key) if origin is not None else {
                "status": "INVALID_FORECAST_ORIGIN", "reason": "İstanbul 00.00 kesimi gerekir."}
        except Exception:
            logger.exception("Uygunluk kontrolü başarısız, görev %s", key)
            row = {"status": "INFERENCE_ERROR", "reason": "Uygunluk hesaplanamadı."}
        result[key] = _state(row)
    return "AVAILABLE", result


def _section(series, resolution, origin, is_direction):
    return (direction if is_direction else prices).compute(series, origin, resolution)


def _single(series_id, mode, forecast_origin, snapshot_id, direction=False):
    if not _available_snapshot(snapshot_id):
        return _error(series_id, "SNAPSHOT_UNAVAILABLE")
    if get_product(series_id) is None:
        return _error(series_id, "UNKNOWN_SERIES")
    resolution = "daily" if mode == "short_term" else mode
    origin = _origin_options({resolution: forecast_origin})[resolution]
    states, rows = _section([series_id], mode, origin, direction)[series_id]
    return {"series_id": series_id, "snapshot": _snapshot(), "forecast_origin": clean(origin),
            "availability": {k: _state(v) for k, v in states.items()}, "rows": rows,
            "generated_at": now(), "display_date": _snapshot()["display_date"]}


def _compute(series_ids, origins):
    jobs = [("regression", r, origins[r], False) for r in REGRESSION]
    jobs += [("classification", r, origins["daily" if r == "short_term" else r], True) for r in CLASSIFICATION]
    results = {}
    timestamp = now()
    warnings = rt.snapshot[1]["publication_uncertainty"]
    models = {k: registry.metadata(k) for k in rt.inventory()}
    for sid in series_ids:
        try:
            cluster = get_product_cluster(sid)
        except Exception:
            logger.exception("Küme kaydı okunamadı")
            cluster = {"cluster_available": False, "status": "INFERENCE_ERROR", "reason_code": "INFERENCE_ERROR"}
        results[sid] = {"schema_version": SCHEMA_VERSION, "status": "AVAILABLE", "reason_code": None,
                        "series_id": sid, "product": get_product(sid), "snapshot": _snapshot(), "forecast_origins": clean(origins),
                        "regression": {}, "classification": {}, "availability": {}, "clustering": cluster,
                        "models": models, "data_quality": {"hal_publication_uncertainty": warnings},
                        "warnings": ["HAL_PUBLICATION_COVERAGE_UNCERTAIN"], "price_unit": "TL/kg",
                        "generated_at": timestamp, "display_date": _snapshot()["display_date"]}
    for section, mode, origin, is_direction in jobs:
        computed = _section(series_ids, mode, origin, is_direction)
        for sid, (states, rows) in computed.items():
            response = results[sid]
            response[section][mode] = rows
            for i, (k, state) in enumerate(states.items()):
                col = "predicted_class_id" if is_direction else ("predicted_min" if i == 0 else "predicted_max")
                response["availability"][k] = _state(state, sum(x[col] is not None for x in rows))
    for response in results.values():
        states = [v["status"] for v in response["availability"].values()]
        if all(v == "AVAILABLE" for v in states):
            continue
        if any(v in ("AVAILABLE", "PARTIALLY_AVAILABLE") for v in states):
            response.update(status="PARTIALLY_AVAILABLE", reason_code="PARTIALLY_AVAILABLE")
        else:
            response.update(status="NO_FORECAST", reason_code="NO_FORECAST")
    return results


def get_product_forecast(series_id, snapshot_id=None, daily_origin=None, weekly_origin=None, monthly_origin=None, *, use_cache=True):
    if not _available_snapshot(snapshot_id):
        return _error(series_id, "SNAPSHOT_UNAVAILABLE")
    if get_product(series_id) is None:
        return _error(series_id, "UNKNOWN_SERIES")
    requested = {"daily": daily_origin, "weekly": weekly_origin, "monthly": monthly_origin}
    origins = _origin_options(requested)
    if not use_cache:
        return _compute([series_id], origins)[series_id]
    cache = _cache()
    key = _cache_key(series_id, origins, requested)
    response = cache.get(key)
    if response is None:
        response = _compute([series_id], origins)[series_id]
        if _cacheable(response):
            cache.put_many([(key, response)])
    return response


def _cacheable(response):
    return not any(v["status"] in ("MODEL_UNAVAILABLE", "INFERENCE_ERROR") for v in response["availability"].values())


def populate_cache():
    if not _snapshot():
        raise RuntimeError("Etkin inference anlık görüntüsü yok")
    origins = _origin_options({})
    responses = _compute(rt.catalog().index.tolist(), origins)
    _cache().put_many((_cache_key(sid, origins), value) for sid, value in responses.items() if _cacheable(value))
    return responses


if __name__ == "__main__":
    print(f"{len(populate_cache())} seri işlendi.")

