"""Read the separately versioned inference snapshot and assemble FX as of the requested day."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import pandas as pd

DAY = pd.Timedelta(days=1)
RATES = ("usd_try", "eur_try")


@lru_cache(maxsize=4)
def selected(root):
    override = os.environ.get("HAL_INFERENCE_CONFIG")
    config = Path(override) if override else root / "configs/integration/inference_snapshot.json"
    if not config.is_absolute():
        config=root/config
    if not config.is_file():
        if override:
            raise FileNotFoundError(config)
        return None
    pointer = json.loads(config.read_text(encoding="utf-8-sig"))
    path = Path(pointer["manifest"])
    path = path if path.is_absolute() else root / path
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pointer["manifest_sha256"]:
        raise ValueError("Inference manifest SHA-256")
    manifest = json.loads(raw.decode("utf-8-sig"))
    for name, digest in manifest["files"].items():
        with (path.parent / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Inference snapshot SHA-256: {name}")
    return path.parent, manifest


@lru_cache(maxsize=4)
def fx_grid(root):
    from . import integration_runtime
    folder, meta = integration_runtime.snapshot or selected(root)
    data = pd.read_parquet(folder / "fx_observations.parquet").sort_values("fx_available_date")
    calendar_end=pd.Timestamp(meta.get("fx_coverage_through",meta["fx_end"]))+DAY
    data["effective_day"]=data.fx_available_date.dt.ceil("D")
    calendar_end=max(calendar_end,data.effective_day.max())
    data=data.sort_values(["effective_day","fx_observation_date"])
    # Late older bulletins cannot replace a newer observation already available.
    data=data.loc[data.fx_observation_date.eq(data.fx_observation_date.cummax())]
    data=data.drop_duplicates("effective_day",keep="last")
    dates=pd.date_range(data.effective_day.min(),calendar_end)
    return data.set_index("effective_day",verify_integrity=True).reindex(dates).ffill()


def fx_at(origin, resolution, root):
    grid = fx_grid(root)
    if origin not in grid.index:
        return {}
    now = grid.loc[origin]
    previous = grid.shift(7).loc[origin]
    result = {"fx_observation_date": now.fx_observation_date,
              "fx_available_date": now.fx_available_date}
    for col in RATES:
        stem = col[:3]
        result[col] = now[col]
        result[f"{stem}_data_age_days"] = (origin - now.fx_observation_date).days
        result[f"{stem}_change_7d_pct"] = 100*(now[col]/previous[col]-1)
        if resolution == "monthly":
            agg = grid.loc[grid.index < origin, col].groupby(lambda day: day.to_period("M")).agg(["mean","count"])
            means = agg["mean"].where(agg["count"].eq(agg.index.days_in_month))
            period = origin.to_period("M") - 1
            result[f"{col}_last_complete_month_mean"] = means.get(period, float("nan"))
            for n in (1,3,12):
                result[f"{col}_complete_month_change_{n}m_pct"] = 100*(means/means.shift(n)-1).get(period, float("nan"))
    return result
