"""Shared JSON-safe types and forecast calendar."""
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0"
ZONE = ZoneInfo("Europe/Istanbul")
RESOLUTIONS = ("daily", "weekly", "monthly")
REGRESSION = {r: (f"{r}_min", f"{r}_max") for r in RESOLUTIONS}
CLASSIFICATION = {"short_term": "short_term_direction", "weekly": "weekly_direction", "monthly": "monthly_direction"}
LABELS = ("DOWN", "FLAT", "UP")
LABELS_TR = ("Düşüş", "Yatay", "Artış")


def iso(value):
    return value.date().isoformat()


def now():
    return datetime.now(ZONE).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return iso(value) if value.tz is None else value.isoformat()
    return value


def origin_date(value):
    try:
        day = pd.Timestamp(value)
        if pd.isna(day):
            return None
        if day.tz is not None:
            local = day.tz_convert(ZONE)
            if local != local.normalize():
                return None
            day = local.tz_localize(None)
        return day if day == day.normalize() else None
    except (ValueError, TypeError, OverflowError):
        return None


def periods(origin, mode):
    """Return expected targets even when the model has insufficient history."""
    if origin is None or (mode == "monthly" and origin.day != 1):
        return []
    count = {"daily": 7, "weekly": 4, "monthly": 6, "short_term": 1}[mode]
    result = []
    for h in range(1, count + 1):
        if mode == "monthly":
            start = origin + pd.offsets.MonthBegin(h - 1)
            end = start + pd.offsets.MonthEnd()
        else:
            stride = 1 if mode == "daily" else 7
            start = origin + pd.Timedelta(days=1 + (h - 1) * stride)
            end = start + pd.Timedelta(days=stride - 1)
        result.append({"horizon": None if mode == "short_term" else h,
                       "target_start": iso(start), "target_end": iso(end)})
    return result

