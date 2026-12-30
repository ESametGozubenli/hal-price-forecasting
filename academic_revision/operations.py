"""Data acceptance, experiment identity, and Windows technical worker."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from stage_a import GROUPS, sha

IDENTITY = ("task", "algorithm", "data_sha256", "feature_group", "feature_sha256",
            "target", "transform", "approach", "fold", "fit_cutoff", "split_sha256",
            "parameters", "seed", "device", "preprocessing_sha256", "code_sha256", "versions")
STATES = {"PENDING", "RUNNING", "COMPLETED", "FAILED", "INTERRUPTED", "REUSED", "BLOCKED"}

def identity(spec):
    if any(key not in spec or spec[key] is None for key in IDENTITY):
        raise ValueError("Missing experiment provenance")
    return hashlib.sha256(json.dumps({key: spec[key] for key in IDENTITY},
                                    sort_keys=True, allow_nan=False).encode()).hexdigest()

def atomic_json(path, body):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(body, stream, ensure_ascii=False, allow_nan=False, indent=2)
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

def valid_artifacts(root, hashes):
    root = Path(root).resolve()
    if not hashes:
        return False
    for name, digest in hashes.items():
        file = (root / name).resolve()
        if not file.is_relative_to(root) or not file.is_file() or sha(file) != digest:
            return False
    return True

def completed(root, record, spec):
    return (record.get("state") in {"COMPLETED", "REUSED"} and record.get("id") == identity(spec)
            and valid_artifacts(root, record.get("artifacts", {})))

def run_technical_queue(folder, jobs, execute):
    """Persist fold-level status under one process lock; no training entry point."""
    import msvcrt
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for spec in jobs:
            if spec.get("stage") != "technical_smoke":
                raise ValueError("Phase A queue only accepts synthetic technical jobs")
            key = identity(spec)
            target = folder / (key + ".json")
            old = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
            if completed(folder, old, spec):
                atomic_json(target, old | {"state": "REUSED"})
                continue
            record = {"id": key, "experiment": spec, "pid": os.getpid()}
            if old.get("state") == "RUNNING":
                atomic_json(target, old | {"state": "INTERRUPTED"})
                record["recovered_interruption"] = True
            atomic_json(target, record | {"state": "RUNNING"})
            try:
                artifacts = execute(spec, folder)
                if not valid_artifacts(folder, artifacts):
                    raise ValueError("Missing or invalid job artifacts")
            except Exception as exc:
                atomic_json(target, record | {"state": "FAILED", "error": type(exc).__name__})
                raise
            atomic_json(target, record | {"state": "COMPLETED", "artifacts": artifacts})

def check_delivery(root, manifest, required_roles):
    if not manifest.get("version") or not manifest.get("artifacts"):
        raise ValueError("Missing version or artifacts")
    artifacts = manifest["artifacts"]
    roles = {item["role"] for item in artifacts.values()}
    if not set(required_roles) <= roles:
        raise ValueError("Incomplete delivery")
    if not valid_artifacts(root, {path: item["sha256"] for path, item in artifacts.items()}):
        raise ValueError("Invalid artifact path or hash")
    return {"integrity": "PASS", "semantic_acceptance": "BLOCKED_PENDING_SCHEMA_VALIDATION"}

def select_external(group, approved_columns, availability_status):
    sources = GROUPS[group]
    if any(availability_status.get(source) != "verified" for source in sources):
        raise ValueError("Source availability not independently accepted")
    columns = [column for source in sources for column in approved_columns[source]]
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate external feature")
    return columns

def create_study(path, spec, *, task, seed):
    import optuna
    if spec.get("stage") != "cv":
        raise ValueError("Optuna may only operate on development CV")
    if spec["algorithm"] == "linear":
        raise ValueError("No tuning for Linear Regression")
    path = Path(path).resolve()
    return optuna.create_study(
        storage=f"sqlite:///{path.as_posix()}", study_name=identity(spec), load_if_exists=True,
        direction="maximize" if task == "classification" else "minimize",
        sampler=optuna.samplers.TPESampler(seed=seed), pruner=optuna.pruners.MedianPruner())

def optimize_development(study, folds, suggest, evaluate_fold, *, cap=5):
    import optuna
    if len(folds) != 3 or not 1 <= cap <= 5:
        raise ValueError("Expected three development folds and at most five trials")
    remaining = max(0, cap - len(study.trials))
    def objective(trial):
        params = suggest(trial)
        metrics = []
        start = datetime.now(timezone.utc)
        try:
            for index, fold in enumerate(folds):
                value = float(evaluate_fold(fold, params))
                if not math.isfinite(value):
                    raise ValueError("Non-finite fold metric")
                metrics.append(value)
                trial.report(sum(metrics) / len(metrics), index)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return sum(metrics) / len(metrics)
        except Exception as exc:
            trial.set_user_attr("error_type", type(exc).__name__)
            raise
        finally:
            trial.set_user_attr("fold_metrics", metrics)
            trial.set_user_attr("seconds", (datetime.now(timezone.utc) - start).total_seconds())
    if remaining:
        study.optimize(objective, n_trials=remaining)

def worker(folder):
    import msvcrt
    folder = Path(folder)
    status = folder / "status.json"
    started = datetime.now(timezone.utc).isoformat()
    with (folder / "worker.lock").open("a+b") as mutex:
        mutex.seek(0)
        try:
            msvcrt.locking(mutex.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return 2
        previous = json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}
        if previous.get("state") == "COMPLETED" and valid_artifacts(folder, previous.get("artifacts")):
            return 0
        base = {"pid": os.getpid(), "started": started, "kind": "technical_smoke_no_fit",
                "recovered_interruption": previous.get("state") == "RUNNING"}
        atomic_json(status, base | {"state": "RUNNING"})
        try:
            artifact = folder / "proof.json"
            atomic_json(artifact, {"pid": os.getpid(), "real_fits": 0})
            atomic_json(status, base | {"state": "COMPLETED", "artifacts": {"proof.json": sha(artifact)}})
        except Exception as exc:
            atomic_json(status, base | {"state": "FAILED", "error": type(exc).__name__})
            raise
    return 0

def launch(folder):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "stdout.log").open("ab") as stdout, (folder / "stderr.log").open("ab") as stderr:
        process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "worker", str(folder)],
                                   stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    return process.pid

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("worker", "launch"))
    parser.add_argument("folder")
    options = parser.parse_args()
    if options.action == "worker":
        sys.exit(worker(options.folder))
    print(launch(options.folder))
