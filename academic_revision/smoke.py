"""Run only synthetic technical cases; no user data is read by the fits."""
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from stage_a import ALGORITHMS, PROJECT, create, direction, fit_tabular, sha, transform, TwoStage, score
from operations import identity, completed, check_delivery, select_external, create_study

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
records = []
def check(name, fn, module=None):
    start = perf_counter()
    try:
        if module and importlib.util.find_spec(module) is None:
            records.append({"test": name, "status": "BLOCKED", "reason": f"{module} unavailable"})
            return
        fn()
    except Exception as exc:
        records.append({"test": name, "status": "FAILED", "seconds": perf_counter()-start,
                        "reason": str(exc)[:350]})
    else:
        records.append({"test": name, "status": "PASSED", "seconds": perf_counter()-start})

rng = np.random.default_rng(42)
frame = pd.DataFrame({"x": rng.normal(size=90), "series": ["a", "b", "c"]*30,
                      "target": np.tile([0, 1, 2], 30)})
schema = SimpleNamespace(numeric=("x",), categorical=("series",))
def tabular(task, name, device):
    params = {"n_estimators": 4} if name in {"random_forest", "extra_trees", "xgboost", "lightgbm"} else (
        {"iterations": 4} if name == "catboost" else {})
    training, evaluation = frame.iloc[:60], frame.iloc[60:].assign(series="unseen")
    model, prediction, _ = fit_tabular(task, name, schema, training, evaluation, "target", params=params, device=device)
    value = prediction["prediction"]
    assert value.shape == (30,) and np.isfinite(value).all()
    if name == "xgboost" and device == "cuda:0":
        config = json.loads(model["model"].get_booster().save_config())
        assert config["learner"]["generic_param"]["device"].startswith("cuda")
    if name == "linear_svc":
        assert "decision_function" in prediction and "predict_proba" not in prediction
    model_file = out / "temporary.joblib"
    try:
        joblib.dump(model, model_file)
        reloaded = np.asarray(joblib.load(model_file).predict(evaluation[["x", "series"]])).reshape(-1)
        np.testing.assert_allclose(reloaded, value)
    finally:
        model_file.unlink(missing_ok=True)

for task, names in ALGORITHMS.items():
    for name in names:
        if name not in {"mlp", "lstm"}:
            check(f"{task}/{name}/cpu", lambda: tabular(task, name, "cpu"))
for name, device in [("xgboost", "cuda:0"), ("catboost", "cuda:0"),
                     ("lightgbm", "cuda:0"), ("lightgbm", "opencl")]:
    for task in ALGORITHMS:
        check(f"{task}/{name}/{device}", lambda: tabular(task, name, device))

def neural(task, name, device, mixed_precision=False):
    import torch
    model = create(task, name, {"input_size": 3, "epochs": 1, "static_size": 2,
                               "mixed_precision": mixed_precision}, device=device)
    batch = {"x": torch.randn(6, 5, 3) if name == "lstm" else torch.randn(6, 3),
             "lengths": torch.tensor([5, 4, 3, 2, 1, 3]), "static": torch.zeros(6, 2),
             "y": torch.tensor([0, 1, 2, 0, 1, 2])}
    validation = dict(batch, x=batch["x"] + 0.25)
    model.fit([batch], [validation])
    result = model.predict([validation])
    assert np.isfinite(result["prediction"]).all() and result["prediction"].shape == (6,)
    if name == "lstm":
        modified = batch["x"].clone()
        for i, length in enumerate(batch["lengths"]):
            modified[i, length:] = 1000
        with torch.inference_mode():
            torch.testing.assert_close(model.forward_batch(batch), model.forward_batch(dict(batch, x=modified)))
    artifact = out / "technical.pt"
    try:
        model.save(artifact)
        loaded = type(model).load(artifact, device)
        for key in result:
            np.testing.assert_allclose(result[key], loaded.predict([validation])[key], rtol=1e-5, atol=1e-6)
        if mixed_precision:
            with torch.inference_mode():
                full = model.forward_batch(validation)
                with torch.autocast(device_type="cuda"):
                    reduced = model.forward_batch(validation)
            torch.testing.assert_close(full, reduced.float(), rtol=.05, atol=.02)
    finally:
        artifact.unlink(missing_ok=True)

for task in ALGORITHMS:
    for name in ("mlp", "lstm"):
        for device in ("cpu", "cuda:0"):
            check(f"{task}/{name}/{device}", lambda: neural(task, name, device), "torch")
check("lstm/cuda/amp", lambda: neural("regression", "lstm", "cuda:0", True), "torch")

def transformation():
    for mode in ("direct", "log", "relative_log", "residual"):
        original = [3, 5]
        np.testing.assert_allclose(transform(transform(original, mode, [2, 4]), mode, [2, 4], inverse=True), original)
    np.testing.assert_array_equal(direction([-3.1, -3, 3, 3.1], 3), [0, 1, 1, 2])
    X = np.arange(24).reshape(-1, 1)
    y = np.tile([0, 1, 2], 8)
    model = TwoStage(LogisticRegression(), LogisticRegression()).fit(X, y)
    assert model.predict(X).shape == y.shape

def evaluation():
    daily = pd.DataFrame({"series_id": ["a"]*7+["b"]*7, "forecast_origin": ["2024-01-01"]*14,
                          "horizon": list(range(1, 8))*2, "actual": [10]*14,
                          "prediction": [12]*7+[14]*7, "observed_horizon_mask": [True]*14})
    assert score(daily, "regression", "daily")["primary"] == 3
    assert score(daily.assign(prediction=10), "regression", "daily")["primary"] == 0
    from stage_a import block_bootstrap, comparison
    left = pd.DataFrame({"series_id": ["a", "b"]*3, "forecast_origin": [
        "2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01", "2024-03-01", "2024-03-01"],
        "actual": 5., "prediction": 6.})
    pairs, coverage = comparison(left, left.assign(prediction=7.), ["series_id", "forecast_origin"])
    assert coverage["common"] == 6
    result = block_bootstrap(pairs, block_days=28, horizon_days=7, repetitions=8, seed=42,
                             metric=lambda rows: (rows.prediction_other - rows.prediction).mean())
    assert result["blocks"] == 3 and result["interval"] == [1., 1.]

def guard():
    from stage_a import development_split
    from common.splitting.temporal import Fold, split_fold
    origins = pd.date_range("2024-01-01", periods=40)
    dates = pd.DataFrame({"origin": origins, "h": 7, "start": origins + pd.Timedelta(days=7),
                          "end": origins + pd.Timedelta(days=7),
                          "available": origins + pd.Timedelta(days=8), "y": 5.})
    contract = SimpleNamespace(origin="origin", uses_horizon=True, resolution="daily", task="regression",
                               start="start", end="end", horizon="h", available="available",
                               target="y", membership_columns={}, observation_columns={})
    try:
        development_split(dates, contract, None, "horizon", stage="retrospective")
    except ValueError:
        pass
    else:
        raise AssertionError("Retrospective selection allowed")
    fold = Fold("check", "2024-01-01", "2024-01-28", "2024-01-29", "2024-02-10")
    from unittest.mock import patch
    with patch("common.splitting.temporal.effective_observations", return_value=pd.Series(True, index=dates.index)):
        train, _, audit = split_fold(dates, contract, fold, "horizon")
    assert train.available.le(pd.Timestamp(audit["fit_cutoff"])).all()
    assert audit["late_targets_filtered"] > 0

def provenance():
    from operations import IDENTITY
    spec = dict.fromkeys(IDENTITY, "synthetic")
    artifact = out / "proof.txt"
    artifact.write_text("synthetic", encoding="utf-8")
    refs = {artifact.name: sha(artifact)}
    record = {"state": "COMPLETED", "id": identity(spec), "artifacts": refs}
    assert completed(out, record, spec)
    assert not completed(out, record | {"state": "INTERRUPTED"}, spec)
    assert not completed(out, record, spec | {"target": "different"})
    assert check_delivery(out, {"version": "smoke", "artifacts": {artifact.name: {
        "role": "schema", "sha256": refs[artifact.name]}}}, ["schema"])["integrity"] == "PASS"
    artifact.unlink()
    assert select_external("E0", {}, {}) == []

def storage():
    import optuna
    from operations import IDENTITY
    spec = dict.fromkeys(IDENTITY, "synthetic") | {"stage": "cv", "algorithm": "ridge"}
    path = out / "test_optuna.sqlite"
    study = create_study(path, spec, task="regression", seed=42)
    study.add_trial(optuna.trial.create_trial(value=1.0))
    assert create_study(path, spec, task="regression", seed=42).trials[-1].value == 1.0

def resume():
    from operations import IDENTITY, atomic_json, run_technical_queue
    folder = out / "queue"
    folder.mkdir(exist_ok=True)
    spec = dict.fromkeys(IDENTITY, "synthetic") | {"stage": "technical_smoke"}
    status = folder / (identity(spec) + ".json")
    atomic_json(status, {"state": "RUNNING"})
    def execute(job, root):
        artifact = root / "resume-proof.json"
        atomic_json(artifact, {"seed": job["seed"]})
        return {artifact.name: sha(artifact)}
    run_technical_queue(folder, [spec], execute)
    assert json.loads(status.read_text())["recovered_interruption"]
    run_technical_queue(folder, [spec], lambda *_: (_ for _ in ()).throw(AssertionError("Repeated fit")))
    assert json.loads(status.read_text())["state"] == "REUSED"

def sequence_and_prospective():
    from contracts import SequenceKey, record_prospective, verify_history, validate_direction_delivery
    rows = pd.DataFrame({"series_id": ["a"], "observed_at": ["2024-01-01"],
                         "available_at": ["2024-01-02"], "is_observed": [True]})
    key = SequenceKey("a", pd.Timestamp("2024-01-02"), 1)
    verify_history(key, rows)
    validate_direction_delivery(pd.DataFrame({
        "series_id": ["a", "b", "c"], "forecast_origin": "2024-01-02",
        "target_start": "2024-01-03", "target_end": "2024-01-09",
        "reference_price": 100, "target_price": [97, 103, 103.01],
        "label": [1, 1, 2],
    }), "daily")
    try:
        verify_history(key, rows.assign(available_at="2024-01-03"))
    except ValueError:
        pass
    else:
        raise AssertionError("Future observation accepted")
    record = {"series_id": "a", "horizon": 1, "forecast_origin": "2024-01-02",
              "target_start": "2024-01-03", "target_end": "2024-01-03",
              "generated_at": "2024-01-02", "information_cutoff": "2024-01-02",
              "target_available_at": "2024-01-04", "model_version": "smoke",
              "model_sha256": "a"*64, "data_version": "synthetic", "prediction": 5.0}
    identifier = record_prospective(out, record)
    try:
        record_prospective(out, record | {"prediction": 6.})
    except FileExistsError:
        pass
    else:
        raise AssertionError("Prediction overwritten")
    (out / (identifier+".json")).unlink()

check("transformations_and_direction", transformation)
check("primary_metric", evaluation)
check("temporal_purge", guard)
check("manifest_reuse_and_delivery", provenance)
check("interruption_and_completed_fold_reuse", resume)
check("sequence_availability_and_prospective_immutability", sequence_and_prospective)
check("optuna_storage_no_optimization", storage, "optuna")
(out / "smoke.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
for state in ("PASSED", "FAILED", "BLOCKED"):
    print(state, sum(record["status"] == state for record in records))
for record in records:
    if record["status"] == "FAILED":
        print(record["test"], record["reason"])
