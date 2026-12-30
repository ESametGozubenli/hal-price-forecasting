"""Weekly-only reuse of outer transforms and batch loaders."""
import os
from time import perf_counter

import numpy as np
import psutil

from acceleration_candidate import TransformCache, TransformKey, matrix_bytes, sequence_batch, tabular_batch

GIB = 2**30
CACHE = TransformCache(2 * GIB)
ENABLED = {"cache": False, "batch": False, "threads": False}


def matrices(job, pre, X, y, Xv):
    start = perf_counter()
    # The unchanged, hash-verified loader returns a single ordered pair of
    # outer frames per fold. Frame identity prevents a different object using it.
    key = TransformKey("weekly", job["fold"], "outer",
                       repr((job["data_sha256"], id(X))),
                       repr((job["split_sha256"], id(Xv))),
                       job["feature_sha256"],
                       repr((job["preprocessing_sha256"], job["algorithm"], job["preprocessing"])))
    independent = job["algorithm"] in {"linear", "ridge", "linear_svr", "random_forest", "extra_trees",
                                       "xgboost", "lightgbm", "catboost"}
    hit = key in CACHE.entries
    answer = CACHE.prepare(key, lambda: (pre, pre.fit_transform(X, y)),
                           target_independent=ENABLED["cache"] and independent,
                           estimated_bytes=2 * GIB, available_bytes=psutil.virtual_memory().available)
    if key in CACHE.entries and psutil.virtual_memory().available < 8 * GIB:
        CACHE.entries.clear()
    return (*answer, perf_counter() - start, hit)


def workers(job, X):
    if not ENABLED["threads"] or job["algorithm"] not in {"random_forest", "extra_trees"}:
        return job["n_jobs"]
    physical = psutil.cpu_count(logical=False) or 4
    # Headroom accounts for estimator-private float32 and working copies.
    spare = psutil.virtual_memory().available - 3 * len(X) * X.shape[1] * 4
    return 8 if physical >= 12 and spare >= 18 * GIB else 6 if physical >= 8 and spare >= 12 * GIB else 4


def make_loader(dataset, **kwargs):
    import torch
    from torch.utils.data import DataLoader
    from neural import TabularRows
    from sequence_e0 import LazyWindows
    if not ENABLED["batch"] or not isinstance(dataset, (TabularRows, LazyWindows)):
        return DataLoader(dataset, **kwargs)

    def collate(indices):
        if isinstance(dataset, TabularRows):
            batch = tabular_batch(dataset.features, dataset.target, indices)
        else:
            batch = sequence_batch(dataset, indices)
        return {name: torch.as_tensor(value) for name, value in batch.items()}

    # Identical sampler, epoch generator, shuffle and batch boundaries.
    return DataLoader(range(len(dataset)), collate_fn=collate,
                      pin_memory=(torch.cuda.is_available() and os.environ.get("HAL_WEEKLY_CPU") != "1"),
                      **kwargs)


def make_neural(*args, **kwargs):
    from neural import Neural
    if not ENABLED["batch"]:
        return Neural(*args, **kwargs)
    import torch

    class TransferNeural(Neural):
        def forward_batch(self, batch):
            x = batch["x"].to(self.device, dtype=torch.float32, non_blocking=True)
            if self.architecture == "mlp":
                return self.model(x)
            lengths = batch["lengths"]
            if self.sequence_length is not None and x.shape[1] > self.sequence_length:
                raise ValueError("Batch exceeds declared length")
            return self.model(x, lengths, batch["static"].to(self.device, dtype=torch.float32, non_blocking=True))

        def loss(self, batch, logits, weights):
            labels = batch["y"].to(self.device, non_blocking=True)
            return torch.nn.functional.l1_loss(logits.squeeze(-1), labels.float())

    return TransferNeural(*args, **kwargs)
