"""Adapt the shared inference service to read-only HTTP queries."""
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta
from threading import RLock
from zoneinfo import ZoneInfo
import sqlite3
import unicodedata
import pandas as pd

from .errors import ApiError

API_VERSION = "1.0.0"
ZONE = ZoneInfo("Europe/Istanbul")
WARNINGS = ["HAL_PUBLICATION_COVERAGE_UNCERTAIN"]


def flags(states, cluster):
    is_available = {k: v["status"] == "AVAILABLE" for k, v in states.items()}
    pairs = {k: all(is_available.get(f"{k}_{side}", False) for side in ("min", "max"))
             for k in ("daily", "weekly", "monthly")}
    regression = all(pairs.values())
    direction = all(is_available.get(k, False) for k in ("short_term_direction", "weekly_direction", "monthly_direction"))
    return dict(full_pairs=pairs, all_regression=regression, all_classification=direction,
                all_supervised=regression and direction, cluster_available=cluster,
                all_ml=regression and direction and cluster)


def search_text(value):
    # Turkish I/İ and accent-insensitive matching, without altering display names.
    value = str(value).translate(str.maketrans({"I": "ı", "İ": "i", "ı": "i"})).casefold().replace("ı", "i")
    return "".join(c for c in unicodedata.normalize("NFKD", value) if not unicodedata.combining(c))


class MLService:
    def __init__(self, expected_snapshot=None):
        from common.inference import forecast_service as engine, integration_runtime as runtime, model_registry as registry
        self.engine = engine
        self.origin_ceiling=runtime.origin_ceiling().date()
        self.monthly_ceiling=runtime.origin_ceiling("monthly").date()
        self.lock = RLock()
        self.snapshot = engine._snapshot()
        if not self.snapshot or expected_snapshot not in (None, self.snapshot["snapshot_id"]):
            raise ValueError("Etkin snapshot doğrulanamadı")
        self.manifest = runtime.snapshot[1]
        self.origins = engine.clean(engine._origin_options({}))
        self.end = date.fromisoformat(self.snapshot["hal_end"])
        self.start = date.fromisoformat(self.snapshot["hal_start"])
        registry.preload()
        inventory = runtime.inventory()
        if len(inventory) != 9:
            raise ValueError("Deployment envanteri eksik")
        classifications = runtime.read(runtime.ROOT / "classification/models/final_classification/manifest.json")["tasks"]
        self.models = {}
        for key, item in inventory.items():
            regulation = item["kind"] == "regression"
            meta = item["metadata"]
            label = meta.get("rule", {}).get("label")
            source = classifications.get(meta.get("resolution"), {}) if not regulation else {}
            experiment = ("E-FX" if label and label.startswith("E-FX") else "E0") if regulation else ("V2" if key == "weekly_direction" else "E0")
            self.models[key] = registry.metadata(key) | {"experiment": experiment, "recipe": label or source.get("source", experiment)}
        self.count = len(inventory)
        latest = runtime.clean_history().reset_index().groupby("series_id", sort=False).tail(1).set_index("series_id")
        latest = latest[["min_price", "max_price", "mid_price"]].add_prefix("latest_")
        prices = engine.clean(latest.to_dict("index"))
        self.products = {row["series_id"]: row for row in engine.list_products()}
        self.categories = []
        for cat in sorted({p["category"] for p in self.products.values()}):
            entries = [p for p in self.products.values() if p["category"] == cat]
            codes = {p["series_id"].split("|k")[1].split("|")[0] for p in entries}
            if len(codes) != 1:
                raise ValueError("Kategori kodu uyuşmazlığı")
            self.categories.append(dict(category=cat, category_code=codes.pop(), series_count=len(entries),
                                        product_count=len({p["product_id"] for p in entries})))
        self.cache = engine._cache()
        cache_ok = False
        if self.cache.path.is_file():
            try:
                with closing(sqlite3.connect(self.cache.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                    cache_ok = db.execute("PRAGMA quick_check").fetchone() == ("ok",)
            except (ValueError, sqlite3.Error):
                cache_ok = False
        summary = {}
        direction = Counter()
        for sid, product in self.products.items():
            cached = self.cache.get(engine._cache_key(sid, engine._origin_options({}))) if cache_ok else None
            availability = cached["availability"] if cached else None
            coverage = flags(availability, product["cluster_available"]) if availability else None
            product.update(series_name=product.get("series_name"), price_unit="TL/kg", **prices[sid],
                           forecast_availability={k: v["status"] for k, v in availability.items()} if availability else None,
                           full_forecast_available=coverage["all_supervised"] if coverage else None,
                           warnings=WARNINGS)
            if coverage:
                summary[sid] = coverage
                direction[cached["classification"]["short_term"][0]["predicted_class"] or "UNAVAILABLE"] += 1
        self.cache_state = "VERIFIED" if len(summary) == len(self.products) else "PARTIAL" if cache_ok else "MISSING_OR_INVALID"
        self.summary = None
        cluster_dist = Counter(p.get("cluster_label") or "UNAVAILABLE" for p in self.products.values())
        if self.cache_state == "VERIFIED":
            self.summary = dict(snapshot_id=self.snapshot["snapshot_id"], last_hal_date=self.end, forecast_origins=self.origins,
                                series_count=len(self.products), product_count=self.manifest["product_count"], categories=self.categories,
                                full_pairs={k: sum(v["full_pairs"][k] for v in summary.values()) for k in ("daily", "weekly", "monthly")},
                                short_term_direction={k: direction[k] for k in ("DOWN", "FLAT", "UP", "UNAVAILABLE")},
                                clusters=dict(cluster_dist), all_ml=sum(v["all_ml"] for v in summary.values()))

    def product(self, sid):
        if sid not in self.products:
            raise ApiError(404, "UNKNOWN_SERIES", "Ürün serisi bulunamadı.")
        return self.products[sid]

    def list(self, category, search, page, page_size, full_forecast_only, cluster_available):
        value = search_text(search or "")
        requested_category = search_text(category) if category else None
        rows = [p for p in self.products.values()
                if (requested_category is None or search_text(p["category"]) == requested_category)
                and (not full_forecast_only or p["full_forecast_available"] is True)
                and (cluster_available is None or p["cluster_available"] == cluster_available)
                and any(value in search_text(p[k] or "") for k in ("product_name", "series_name", "series_id", "product_id"))]
        pos = (page - 1) * page_size
        return dict(items=rows[pos:pos+page_size], total=len(rows), page=page, page_size=page_size, snapshot_id=self.snapshot["snapshot_id"])

    def history(self, sid, start, end, resolution):
        self.product(sid)
        requested_end = end or self.end
        end = min(requested_end, self.end)
        start = start or max(self.start, end - timedelta(days=89))
        if start > requested_end or start > self.end:
            raise ApiError(422, "INVALID_DATE_RANGE", "Tarih aralığı geçersiz veya snapshot sonrasından başlıyor.")
        rows = self.engine.get_product_history(sid, start.isoformat(), end.isoformat())["rows"]
        if rows and resolution != "daily":
            frame = pd.DataFrame(rows)
            periods = pd.to_datetime(frame.date).dt.to_period("W-SUN" if resolution == "weekly" else "M")
            grouped = frame.groupby(periods).agg(mean_min_price=("min_price", "mean"), mean_max_price=("max_price", "mean"),
                       mean_mid_price=("mid_price", "mean"), observation_count=("date", "nunique"))
            grouped["period_start"] = grouped.index.start_time.date
            grouped["period_end"] = grouped.index.end_time.date
            grouped["coverage"] = grouped.observation_count / ((grouped.index.end_time - grouped.index.start_time).days + 1)
            rows = grouped.to_dict("records")
        return dict(series_id=sid, snapshot_id=self.snapshot["snapshot_id"], resolution=resolution, unit="TL/kg",
                    start_date=start, end_date=end, snapshot_end=self.end, clipped=requested_end != end,
                    missing_days="NO_SYNTHETIC_ROWS", rows=rows)

    def forecast(self, sid, *, daily_origin=None, weekly_origin=None, monthly_origin=None, snapshot_id=None):
        self.product(sid)
        if snapshot_id not in (None, self.snapshot["snapshot_id"]):
            raise ApiError(404, "SNAPSHOT_UNAVAILABLE", "İstenen snapshot etkin değil.")
        if monthly_origin and monthly_origin.day != 1:
            raise ApiError(422, "INVALID_FORECAST_ORIGIN", "Aylık başlangıç ayın ilk günü olmalıdır.")
        if (any(x and x > self.origin_ceiling for x in (daily_origin, weekly_origin))
                or monthly_origin and monthly_origin > self.monthly_ceiling):
            raise ApiError(422, "DATA_STALE", "İstenen başlangıç doğrulanmış veri sınırını aşıyor.")
        requested = dict(daily=daily_origin, weekly=weekly_origin, monthly=monthly_origin)
        key = self.engine._cache_key(sid, self.engine._origin_options(requested), requested)
        result = self.cache.get(key)
        if result is None:
            # Native model inference is serialized on cache misses. Cache hits use separate SQLite connections.
            with self.lock:
                result = self.engine.get_product_forecast(sid, daily_origin=daily_origin, weekly_origin=weekly_origin,
                                                          monthly_origin=monthly_origin, snapshot_id=snapshot_id)
        return result | {"responded_at": datetime.now(ZONE).isoformat()}

    def metadata(self):
        refs = sorted({(p["feature_window_start"], p["feature_window_end"]) for p in self.products.values() if p["cluster_available"]})
        from automation.api_reload import status_payload
        return dict(api_version=API_VERSION, schema_version=self.engine.SCHEMA_VERSION, snapshot=self.snapshot, automation=status_payload(),
                    hal_rows=self.manifest["hal_rows"], fx_currency_records=self.manifest["fx_currency_records"],
                    series_count=len(self.products), product_count=self.manifest["product_count"], forecast_origins=self.origins,
                    models=self.models, clustering_reference=[dict(start=a, end=b) for a,b in refs],
                    publication_uncertainty=self.manifest["publication_uncertainty"],
                    limitations=[*self.manifest["limitations"], "Kısa vadeli yön tek bağımsız tahmindir.",
                                 "Uygunluk, model doğruluk oranı değildir. Snapshot canlı veri akışı sağlamaz."])

