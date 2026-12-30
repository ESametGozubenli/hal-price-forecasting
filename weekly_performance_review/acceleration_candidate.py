"""Unconnected weekly acceleration candidates. Never launch a training worker."""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TransformKey:
    resolution: str
    fold: int
    scope: str
    fit_rows_sha256: str
    evaluation_rows_sha256: str
    features_sha256: str
    transform_sha256: str


class TransformCache:
    """One bounded entry, restricted to explicitly target-independent transformations."""
    def __init__(self, capacity_bytes):
        self.capacity_bytes = capacity_bytes
        self.entries = OrderedDict()

    def prepare(self, key, fit, *, target_independent, estimated_bytes, available_bytes):
        if not target_independent:
            return fit()
        if key.scope not in {"inner", "outer"}:
            raise ValueError("Unknown preprocessing scope")
        if key in self.entries:
            return self.entries[key]
        self.entries.clear()
        result = fit()
        size = sum(matrix_bytes(matrix) for matrix in result[1:])
        if size <= min(estimated_bytes, self.capacity_bytes, available_bytes // 4):
            self.entries[key] = result
        return result


def matrix_bytes(matrix):
    if hasattr(matrix, "indptr"):
        return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    return matrix.nbytes


def tree_threads(*, physical, available_bytes, estimated_headroom_bytes):
    """Conservative CPU budget; leave memory headroom for the active fold."""
    gib = 2**30
    free_after_working_set = available_bytes - estimated_headroom_bytes
    if free_after_working_set < 4 * gib:
        return min(2, max(1, physical))
    if free_after_working_set < 12 * gib:
        return min(4, physical)
    return min(6, max(1, physical // 2))


def tabular_batch(features, target, indices):
    """Densify one batch in requested order, including repeated indices."""
    rows = features[indices]
    if hasattr(rows, "toarray"):
        rows = rows.toarray()
    return {"x": np.asarray(rows, dtype=np.float32), "y": np.asarray(target)[indices]}


def sequence_batch(dataset, indices):
    """Gather lazy sequence rows by series, with original batch ordering."""
    selection = np.asarray(indices, dtype=np.int64)
    sids = dataset.sids[selection]
    stops = dataset.stops[selection]
    width = len(dataset.preprocessing["center"])
    x = np.zeros((len(selection), dataset.length, 2 * width + 2), dtype=np.float32)
    lengths = np.minimum(stops, dataset.length)
    for sid in dict.fromkeys(sids):
        positions = np.flatnonzero(sids == sid)
        dates, values, observed = dataset.groups[sid]
        starts = stops[positions] - lengths[positions]
        offsets = np.arange(dataset.length)
        mask = offsets[None, :] < lengths[positions, None]
        indices_in_series = starts[:, None] + offsets
        safe = np.minimum(indices_in_series, stops[positions, None] - 1)
        section = values[safe]
        present = np.isfinite(section)
        normalized = np.where(
            present, (section - dataset.preprocessing["center"]) / dataset.preprocessing["spread"], 0
        )
        age = (dataset.origins[selection[positions], None] - dates[safe]).astype(np.float32) / 365.25
        payload = np.concatenate(
            (normalized, present, observed[safe, None], age[..., None]), axis=-1
        )
        x[positions] = np.where(mask[..., None], payload, 0)
    angle = dataset.month[selection] * np.pi / 6
    return {
        "x": x,
        "lengths": lengths,
        "static": np.column_stack((dataset.horizons[selection], np.sin(angle), np.cos(angle))).astype(np.float32),
        "y": dataset.target[selection],
    }
