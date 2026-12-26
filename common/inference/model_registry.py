"""Use only the declared deployment inventory and its verified package loaders."""
from functools import lru_cache
from threading import RLock

from classification.scripts import final_classification_inference
from . import integration_runtime as runtime

_lock = RLock()


@lru_cache(maxsize=9)
def _package(model_id):
    item = runtime.inventory()[model_id]
    if item["kind"] == "classification":
        path = runtime.ROOT / item["path"]
        if runtime.sha(path) != item["sha256"]:
            raise ValueError("Sınıflandırma deployment modeli SHA-256")
        return final_classification_inference.load(path.parent)
    return runtime.load_model(item)


def package(model_id):
    with _lock:
        return _package(model_id)


def metadata(model_id):
    item = runtime.inventory()[model_id]
    meta = item["metadata"]
    return {"model_id": model_id, "algorithm": item["algorithm"], "sha256": item["sha256"],
            "model_version": meta.get("model_version", meta.get("artifact_version")),
            "model_training_cutoff": meta.get("fit_cutoff", meta.get("training_cutoff")),
            "role": item["role"]}


def preload():
    for model_id in runtime.inventory():
        package(model_id)

