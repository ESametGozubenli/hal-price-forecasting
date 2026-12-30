"""Provisional interfaces pending Burak/Resul schema acceptance."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Protocol
import pandas as pd

KEYS = ("series_id", "forecast_origin", "target_start", "target_end", "horizon")
PROSPECTIVE_FIELDS = ("generated_at", "information_cutoff", "data_version", "model_version",
                      "model_sha256", *KEYS, "prediction", "target_available_at")
PROSPECTIVE_OUTCOME = ("prediction_id", "actual", "observed_at", "evaluation_status")
ANALYSIS_GROUPS = ("series_id", "category", "horizon", "season", "volatility_band",
                   "data_age_band", "price_move_band", "actual_class")
BASELINES = {"regression": ("naive", "seasonal_naive", "moving_average"),
             "classification": ("dummy", "always_flat", "momentum", "seasonal_direction",
                                "regression_derived_direction")}

def record_prospective(folder, record):
    """Exclusive create keeps frozen predictions separate from later outcomes."""
    if set(record) != set(PROSPECTIVE_FIELDS):
        raise ValueError("Unexpected prospective record fields")
    cutoff = pd.Timestamp(record["information_cutoff"])
    generated = pd.Timestamp(record["generated_at"])
    origin = pd.Timestamp(record["forecast_origin"])
    start = pd.Timestamp(record["target_start"])
    end = pd.Timestamp(record["target_end"])
    available = pd.Timestamp(record["target_available_at"])
    if not cutoff <= origin <= start <= end < available or not cutoff <= generated < available:
        raise ValueError("Invalid prospective timing")
    if len(record["model_sha256"]) != 64:
        raise ValueError("Invalid model fingerprint")
    int(record["model_sha256"], 16)
    key = {name: record[name] for name in (*KEYS, "model_sha256", "model_version")}
    identifier = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    payload = json.dumps(record, sort_keys=True, allow_nan=False)
    file = Path(folder) / (identifier + ".json")
    with file.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return identifier

@dataclass(frozen=True)
class SequenceKey:
    series_id: str
    origin: pd.Timestamp
    horizon: int

class SequenceSource(Protocol):
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> tuple[SequenceKey, pd.DataFrame, object, object]:
        """Return key, dated observations, static encoded features and target."""

def verify_history(key, rows):
    required = {"series_id", "observed_at", "available_at", "is_observed"}
    if not required <= set(rows) or rows.empty:
        raise ValueError("Missing sequence provenance")
    observed = pd.to_datetime(rows.observed_at)
    available = pd.to_datetime(rows.available_at)
    if (not rows.series_id.eq(key.series_id).all() or not observed.is_monotonic_increasing
            or observed.duplicated().any() or not observed.lt(key.origin).all()
            or not available.le(key.origin).all() or not observed.le(available).all()
            or not rows.is_observed.eq(True).all()):
        raise ValueError("Sequence contains an unavailable, missing or foreign observation")

def validate_direction_delivery(frame, resolution):
    """Verify supplied labels without constructing a new training dataset."""
    import numpy as np
    from common.evaluation.metrics import direction as archived_direction
    if resolution not in {"daily", "weekly", "monthly"}:
        raise ValueError("Unknown classification resolution")
    key_columns = list(KEYS if resolution != "daily" else KEYS[:-1])
    if frame.duplicated(key_columns).any():
        raise ValueError("Duplicate classification key")
    threshold = "0.05" if resolution == "monthly" else "0.03"
    prices = frame[["reference_price", "target_price"]].to_numpy(float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Invalid reference or target price")
    expected = [archived_direction(previous, future, threshold) for previous, future in prices]
    if not frame["label"].eq(expected).all():
        raise ValueError("Invalid target class or threshold edge")

def collate_sequences(examples, *, input_columns):
    import numpy as np
    import torch
    from torch.nn.utils.rnn import pad_sequence
    arrays, static, targets = [], [], []
    for key, rows, features, target in examples:
        verify_history(key, rows)
        values = rows.loc[:, input_columns].to_numpy(dtype="float32")
        if not np.isfinite(values).all():
            raise ValueError("Encode missing fields explicitly in the fold adapter")
        arrays.append(torch.from_numpy(values))
        static.append([*features, key.horizon])
        targets.append(target)
    return {"x": pad_sequence(arrays, batch_first=True),
            "lengths": torch.tensor([len(array) for array in arrays]),
            "static": torch.tensor(static, dtype=torch.float32), "y": torch.as_tensor(targets)}
