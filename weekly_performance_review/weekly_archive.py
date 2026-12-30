"""Check every archived weekly OOF against a shared full-fold comparison."""
from functools import lru_cache
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import run_e0_regression as base


def archive_index():
    path = base.HOME / "evidence/reuse.json"
    return {(r["target"], r["algorithm"], int(r["fold"][-1])): r
            for r in json.loads(path.read_text(encoding="utf-8"))
            if r["task"] == "regression" and r["resolution"] == "weekly"
            and r["category"] == "VERIFY_AFTER_DELIVERY"}


@lru_cache(maxsize=3)
def verify_fold(fold):
    (train, y, tr), (valid, yv, va) = base.frames("weekly", fold)
    source = base.PROJECT / "data/regression/burak_17_1/adapter/weekly.parquet"
    file = pq.ParquetFile(source)
    member = f"member_fold_{fold}"
    keys = ["series_id", "reference_date", "horizon"]
    target = list(y)
    columns = list(dict.fromkeys([*keys, *train, *target, member, "label_available_at"]))
    base.require(set(columns) <= set(file.schema_arrow.names), "Archive schema is missing required projection")
    cut = pd.Timestamp(base.FIT["weekly"][f"cv_fold_{fold}"]["model_fit_date"])
    partitions = [(train, y, tr), (valid, yv, va)]
    expected = [pd.MultiIndex.from_frame(meta[base.KEY]) for _, _, meta in partitions]
    visited = [np.zeros(len(index), dtype=bool) for index in expected]
    for batch in file.iter_batches(batch_size=25000, columns=columns):
        data = batch.to_pandas()
        known = data[target].notna().all(axis=1)
        for i, mask in enumerate((data[member].eq("train") & data.label_available_at.le(cut),
                                  data[member].eq("evaluation"))):
            part = data.loc[mask & known]
            if part.empty:
                continue
            pos = expected[i].get_indexer(pd.MultiIndex.from_frame(part[keys]))
            if (pos < 0).any() or len(set(pos)) != len(pos) or visited[i][pos].any():
                return "Archive partition keys differ"
            visited[i][pos] = True
            X, Y, meta = partitions[i]
            if not np.array_equal(part.label_available_at.to_numpy(), meta.target_available_at.iloc[pos].to_numpy()):
                return "Archive label availability differs"
            for name in [*X, *Y]:
                ref = (X if name in X else Y)[name].iloc[pos]
                col = part[name]
                if pd.api.types.is_numeric_dtype(ref):
                    same = np.array_equal(ref.to_numpy(dtype=float), col.to_numpy(dtype=float), equal_nan=True)
                else:
                    same = ref.astype("string").fillna("<NA>").tolist() == col.astype("string").fillna("<NA>").tolist()
                if not same:
                    return f"Archive column differs: {name}"
    return None if all(bits.all() for bits in visited) else "Archive partition missing keys"


def verify_candidate(job, candidates, preflight):
    key = job["target"], job["algorithm"], job["fold"]
    candidate = candidates.get(key)
    if candidate is None:
        return None, "No archived fold"
    if not all(preflight.get(key, {}).values()) or key not in preflight:
        return None, "Archive integrity or recipe preflight failed"
    artifact = base.Path(candidate["artifact"])
    meta = json.loads(artifact.read_text(encoding="utf-8"))
    journal = json.loads((artifact.parent.parent/"status.json").read_text(encoding="utf-8"))
    if base.adapter_sha(base.Path(meta["source"])) != meta["source_sha256"]:
        return None, "Archived input hash changed since preflight"
    if any(base.sha(artifact.parent/name) != journal["files"].get(name)
           for name in ("metadata.json","predictions.csv","fold_result.json")):
        return None, "Archived output changed since preflight"
    if meta["schema"]["target"] != base.SCHEMA["weekly"]["training_Y"][job["target"]=="maximum"]:
        return None, "Archive target differs"
    if job["algorithm"] in base.ITERATIONS and meta.get("early_stopping", {}).get("status") not in {
        "tuned_on_inner_training", "unsafe_inner_split", "empty_inner_feature"
    }:
        return None, "Missing inner chronological proof"
    _, (_, y, evaluation) = base.frames("weekly", job["fold"])
    if meta["feature_order"] != base.SCHEMA["weekly"]["base_X"]:
        return None, "Archive feature order differs"
    if any(meta["versions"].get(k) != job["versions"][k] for k in ("scikit-learn","numpy","pandas")):
        return None, "Archive environment differs"
    if partition_error := verify_fold(job["fold"]):
        return None, partition_error
    predictions = pd.read_csv(artifact.parent/"predictions.csv", parse_dates=["reference_date"])
    predictions = predictions.rename(columns={"reference_date":"forecast_origin"})
    truth = evaluation[base.KEY].assign(actual=y[meta["schema"]["target"]])
    joined = truth.merge(predictions[base.KEY+["actual","prediction"]], on=base.KEY,
                         validate="one_to_one", suffixes=("", "_archive"))
    if len(joined) != len(truth) or len(predictions) != len(truth) or not np.allclose(
        joined.actual, joined.actual_archive, rtol=1e-13, atol=1e-12
    ) or not np.isfinite(joined.prediction).all():
        return None, "Archive OOF key or actual differs"
    return joined.prediction.to_numpy(), None
