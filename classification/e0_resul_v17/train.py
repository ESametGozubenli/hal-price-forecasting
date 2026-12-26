"""Run the audited E0 classification matrix with hash-checked fit checkpoints."""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.exceptions import ConvergenceWarning

from audit import HERE, PROJECT, read, sha, write
sys.path.insert(0, str(PROJECT))
from common.data.dataset import DatasetSchema, select_features
from common.evaluation.metrics import classification_metrics
from common.preprocessing.pipeline_factory import build_preprocessing_pipeline
from common.splitting.temporal import validate_windows
from common.training.early_stopping import ITERATIONS, inner_split, choose_iterations
from common.training.hyperparameters import profiles, settings
from common.training.model_registry import create_model


RUN = HERE / "run"
ALGORITHMS = ("lightgbm", "xgboost", "catboost", "logistic")
SIMPLE = {"logistic": 0, "lightgbm": 1, "xgboost": 1, "catboost": 1}
FOLDS = ["cv_fold_1", "cv_fold_2", "cv_fold_3"]
PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "xgboost", "lightgbm", "catboost", "joblib")
VERSIONS = {name: version(name) for name in PACKAGES}
VERSIONS["python"] = sys.version.split()[0]
RUN.mkdir(exist_ok=True)


def event(status, **details):
    item = {"at": datetime.now(timezone.utc).isoformat(), "status": status, **details}
    with (RUN / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(item, ensure_ascii=False), flush=True)


def resources():
    mem = psutil.virtual_memory()
    proc = psutil.Process()
    return {"memory_total_bytes": mem.total, "memory_available_bytes": mem.available,
            "process_rss_bytes": proc.memory_info().rss, "logical_cpus": psutil.cpu_count(),
            "physical_cpus": psutil.cpu_count(logical=False)}


def gpu_error(error):
    message = str(error).lower()
    return any(bit in message for bit in ("cuda", "gpu", "out of memory", "outofmemory"))


def schema_for(res, audit):
    categorical = ("series_id", "category")
    order = tuple(audit["features"])
    return DatasetSchema(resolution=res, task="classification", target="label",
        numeric=tuple(c for c in order if c not in categorical), categorical=categorical,
        origin="reference_date", horizon=None if res == "daily" else "horizon",
        start="target_start_date", end="target_end_date", available="label_available_at",
        feature_order=order, monthly_origin_policy="include_origin_month_on_first_day",
        calendar={"target_month_number": "month", "target_weekday": "weekday",
                  "target_iso_week": "iso_week", "target_year": "year"})


def score(pred, field):
    summary = classification_metrics(pred.label, pred[field])
    summary["horizons"] = {
        str(key): classification_metrics(part.label, part[field])
        for key, part in pred.groupby("horizon", observed=True)} if "horizon" in pred else {}
    summary["primary_f1"] = (float(np.mean([m["macro_f1"] for m in summary["horizons"].values()]))
                             if summary["horizons"] else summary["macro_f1"])
    summary["coverage"] = summary["n"] / len(pred)
    return summary


def inner_count():
    with (RUN / "progress.jsonl").open(encoding="utf-8") as stream:
        return sum(json.loads(line)["status"] == "inner_call" for line in stream)


def outer_count():
    with (RUN / "progress.jsonl").open(encoding="utf-8") as stream:
        return sum(json.loads(line)["status"] == "outer_call" for line in stream)


def fit_one(frame, schema, audit, data_sha, stage, algorithm):
    res = schema.resolution
    directory = RUN / ("models" if stage == "final_validation" else "cv") / res / stage / algorithm
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / "fit_result.json"
    context = {"resolution": res, "stage": stage, "algorithm": algorithm}
    configuration = profiles()
    freeze = {"data_sha256": data_sha, "profile_sha256": sha(PROJECT / "configs/model_hyperparameters.json"),
              "fold": audit["folds"][stage], "features": list(schema.features),
              "algorithm": algorithm, "library_versions": VERSIONS}
    if result.is_file():
        saved = read(result)
        assert saved["fit_signature"] == freeze
        assert all(sha(directory / p) == digest for p, digest in saved["file_hashes"].items())
        return saved
    lockfiles = (RUN / "device_fallback.json")
    fallbacks = read(lockfiles) if lockfiles.exists() else {}
    preferred = settings("classification", algorithm)
    selected_device = ("cpu" if algorithm in fallbacks else preferred["device"])
    split = frame[stage]
    tr = frame.loc[split.eq(1)]
    va = frame.loc[split.eq(2)]
    assert len(tr) == freeze["fold"]["train_rows"] and len(va) == freeze["fold"]["validation_rows"]
    assert tr[schema.available].le(freeze["fold"]["fit_cutoff"]).all()
    assert va[schema.available].le(freeze["fold"]["selection_cutoff"]).all()
    event("started", **context, train_rows=len(tr), validation_rows=len(va), device=selected_device, **resources())
    started = time.monotonic()
    first_inner, first_outer = inner_count(), outer_count()

    def train(device):
        config = settings("classification", algorithm, device=device)
        wanted = config["model_params"].copy()
        preargs = config["preprocessing"]
        def make_model(params):
            return create_model("classification", algorithm, params, random_state=config["random_state"],
                                n_jobs=config["n_jobs"], categorical=schema.categorical, device=device)
        early = {"status": "not_applicable"}
        if algorithm in ITERATIONS:
            policy = configuration["early_stopping"]
            holdout = inner_split(tr, schema, "full" if res != "monthly" else "horizon",
                                  freeze["fold"]["fit_cutoff"], policy["calendar_fraction"])
            fallback = min(wanted[ITERATIONS[algorithm]], policy["fallback_iterations"])
            def make_inner():
                model = make_model(wanted)
                event("inner_call", **context, device=device, train_rows=len(holdout.train),
                      validation_rows=len(holdout.validation))
                return model
            fitted_rounds, early = choose_iterations(algorithm, holdout, schema,
                build_preprocessing_pipeline("classification", algorithm, schema, preargs),
                make_inner, policy["patience"], fallback)
            wanted[ITERATIONS[algorithm]] = fitted_rounds
            event("inner_complete", **context, **{f"early_{k}": v for k, v in early.items()})
        pre = build_preprocessing_pipeline("classification", algorithm, schema, preargs)
        y = tr.label.to_numpy()
        train_x = pre.fit_transform(select_features(tr, schema), y)
        model = make_model(wanted)
        if algorithm == "logistic":
            model.set_params(verbose=1)
        event("outer_call", **context, device=device, train_rows=len(y))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train_x, y)
        del train_x
        fit_warnings = [str(w.message) for w in caught]
        if algorithm == "logistic":
            model.set_params(verbose=0)
        return pre, model, config, wanted, early, fit_warnings

    try:
        try:
            pre, model, config, params, early, fit_warnings = train(selected_device)
        except Exception as exc:
            if selected_device != "cuda:0" or not gpu_error(exc):
                raise
            fallback_reason = str(exc)[:1500]
            fallbacks[algorithm] = fallback_reason
            write(lockfiles, fallbacks)
            event("gpu_fallback", **context, error=fallback_reason)
        if algorithm in fallbacks and selected_device == "cuda:0":
            pre, model, config, params, early, fit_warnings = train("cpu")
        X = select_features(va, schema)
        probs = np.asarray(model.predict_proba(pre.transform(X)), dtype=float)
        assert np.array_equal(model.classes_, [0, 1, 2])
        assert probs.shape == (len(va), 3) and np.isfinite(probs).all()
        assert (probs >= 0).all() and np.allclose(probs.sum(axis=1), 1, atol=1e-6)
        pred = va[[*schema.primary_key, "category", schema.start, schema.end, "label"]].copy()
        pred[["prob_0", "prob_1", "prob_2"]] = probs
        pred["prediction"] = probs.argmax(axis=1).astype("int8")
        pred["dummy"] = int(np.bincount(tr.label.to_numpy(), minlength=3).argmax())
        pred.to_parquet(directory / "predictions.parquet", index=False, compression="zstd")
        ml, dummy = score(pred, "prediction"), score(pred, "dummy")
        if stage == "final_validation":
            joblib.dump(model, directory / "model.joblib", compress=3)
            joblib.dump(pre, directory / "preprocessing.joblib", compress=3)
            write(directory / "feature_schema.json", asdict(schema))
            write(directory / "class_mapping.json", {"0": "Düşüş", "1": "Yatay", "2": "Artış",
                  "inclusive_flat_threshold_percent": audit["threshold"]})
            write(directory / "metadata.json", {**context, "role": "E0 geliştirme ana doğrulama modeli",
                  "data_version": "Resul-v17-Burak-v17.1-strict-overlay", "forecast_timezone": "Europe/Istanbul",
                  "target_formula": "100*(future midpoint mean - past midpoint mean) / past midpoint mean",
                  "target_observation_contract": {"daily": "reference and target each >=4; 7d full window",
                      "weekly": "reference and all four target weeks each >=4; 28d full window",
                      "monthly": "each calendar month >= ceil(40%) days / >=3 sections; full archive months"}[res],
                  "fit_signature": freeze, "configuration": config, "effective_model_parameters": params,
                  "class_weight": "unweighted", "early_stopping": early, "library_versions": VERSIONS})
            sample = X.iloc[:32]
            sample.to_parquet(directory / "reload_inputs.parquet", index=False)
            np.save(directory / "reload_probabilities.npy", probs[:len(sample)], allow_pickle=False)
            proc = subprocess.run([sys.executable, "-B", str(HERE / "reload.py"), str(directory)],
                                  cwd=HERE, text=True, capture_output=True, env=os.environ)
            assert proc.returncode == 0, proc.stderr
            write(directory / "reload.json", {"status": "verified_in_separate_process", "rows": len(sample),
                                             "result": proc.stdout.strip()})
        files = [p for p in directory.iterdir() if p.is_file() and p.name not in {"fit_result.json", "error.json"}]
        record = {**context, "status": "success", "fit_signature": freeze, "data_version": "Resul-v17-Burak-v17.1-strict-overlay",
                  "metrics": ml, "dummy": dummy, "dummy_class": int(pred.dummy.iloc[0]),
                  "config": config, "effective_model_parameters": params, "early_stopping": early,
                  "seconds": time.monotonic() - started, "warnings": fit_warnings,
                  "inner_calls": inner_count() - first_inner, "outer_calls": outer_count() - first_outer,
                  "iterations_observed": (model.n_iter_.tolist() if algorithm == "logistic" else None),
                  "file_hashes": {p.name: sha(p) for p in files}}
        write(result, record)
        event("completed", **context, primary_f1=ml["primary_f1"], seconds=round(record["seconds"], 1), **resources())
        return record
    except Exception as exc:
        import traceback
        write(directory / "error.json", {**context, "error": str(exc), "traceback": traceback.format_exc(),
                    "inner_calls": inner_count() - first_inner, "outer_calls": outer_count() - first_outer})
        event("failed", **context, error=str(exc)[:1800])
        raise


def finalists(cv):
    average = []
    for algo in ALGORITHMS:
        rows = [f for f in cv if f["algorithm"] == algo]
        if len(rows) != 3:
            continue
        scores = [item["metrics"]["primary_f1"] for item in rows]
        average.append({"algorithm": algo, "mean": float(np.mean(scores)), "std": float(np.std(scores)),
                        "seconds": sum(x["seconds"] for x in rows)})
    remaining = average.copy()
    picked = []
    while remaining and len(picked) < 2:
        best = max(x["mean"] for x in remaining)
        close = [x for x in remaining if best - x["mean"] <= 0.005]
        choice = min(close, key=lambda x: (SIMPLE[x["algorithm"]], x["std"], x["seconds"], -x["mean"]))
        picked.append({**choice, "within_best_0_005": [x["algorithm"] for x in close]})
        remaining.remove(choice)
    return picked, average


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--cv-only", action="store_true")
    args = parser.parse_args()
    audit = read(HERE / "audit.json")["tasks"]
    state = read(HERE / "integration.json")
    integration_path = HERE / "integration.json"
    for res in ("daily", "monthly", "weekly"):
        if args.pilot and res != "daily":
            break
        if state.get(res, {}).get("status") != "verified":
            event("blocked", resolution=res, reason="Veri denetimi veya entegrasyon onaysız")
            continue
        path = HERE / f"{res}_development.parquet"
        data_sha = sha(path)
        assert data_sha == state[res]["sha256"]
        frame = pd.read_parquet(path)
        schema = schema_for(res, audit[res])
        validate_windows(frame, schema)
        if args.pilot:
            fit_one(frame, schema, audit[res], data_sha, FOLDS[0], "lightgbm")
            break
        cv = []
        for algorithm in ALGORITHMS:
            for fold in FOLDS:
                try:
                    cv.append(fit_one(frame, schema, audit[res], data_sha, fold, algorithm))
                except Exception:
                    import traceback
                    traceback.print_exc()
        if args.cv_only:
            del frame
            continue
        selected, ranked = finalists(cv)
        write(RUN / f"{res}_finalists.json", {"ranked": ranked, "selected": selected, "valid_cv": len(cv),
                                             "data_sha256": data_sha, "integration_sha256": sha(integration_path)})
        finals = []
        for candidate in selected:
            try:
                finals.append(fit_one(frame, schema, audit[res], data_sha, "final_validation", candidate["algorithm"]))
            except Exception:
                import traceback
                traceback.print_exc()
        if len(finals) == 2:
            ranking = {x["algorithm"]: x for x in ranked}
            winner = max(finals, key=lambda r: (r["metrics"]["primary_f1"], ranking[r["algorithm"]]["mean"],
                         -ranking[r["algorithm"]]["std"], -r["seconds"]))
            runner_up = next(x for x in finals if x is not winner)
            decision = {"stage": "development_reference_only", "chosen": winner["algorithm"],
                        "runner_up": runner_up["algorithm"],
                        "cv": ranking[winner["algorithm"]], "main_validation": winner["metrics"], "dummy": winner["dummy"],
                        "main_validation_margin": winner["metrics"]["primary_f1"] - runner_up["metrics"]["primary_f1"],
                        "criterion": "Ana doğrulama birincil Macro F1, eşitlikte CV ortalaması, std ve süre.",
                        "model_recipe_sha256": winner["file_hashes"]["metadata.json"],
                        "model_sha256": winner["file_hashes"]["model.joblib"], "fit_signature": winner["fit_signature"]}
            decision_path = RUN / f"{res}_reference_decision.json"
            write(decision_path, decision)
            (RUN / f"{res}_reference_decision.sha256").write_text(f"{sha(decision_path)}  {decision_path.name}\n", encoding="utf-8")
            event("reference_frozen", resolution=res, algorithm=winner["algorithm"])
        del frame


if __name__ == "__main__":
    main()

