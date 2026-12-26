"""Freeze six requested references and refit only the four missing recipes."""
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

from common.splitting.temporal import split_fold
from common.training.artifacts import digest
from common.training.checkpoints import Journal, atomic_json, serial_lock
import finish
import run as r
import study as s
from v3_system import ForecastSystem

ROOT = Path(__file__).resolve().parent / "final_e0_ml_work"
PROJECT = r.PROJECT
OLD_RESULTS = PROJECT / "regression/results/regression_v3"
OLD_REPORTS = PROJECT / "reports/regression_v3"
OLD_MODELS = PROJECT / "regression/models/monthly_v2"
RECIPES = {
    "daily-minimum": "V3.4-lightgbm-t3",
    "daily-maximum": "V3.4-lightgbm-t2",
    "weekly-minimum": "V3.4-lightgbm-t1",
    "weekly-maximum": "V3.4-lightgbm-t2",
    "monthly-minimum": "V2.7-lightgbm",
    "monthly-maximum": "V2.5-catboost-t2",
}


def configure():
    r.OUTPUT = ROOT
    s.application_training_rows = r.application_training_rows
    for attribute in ("CONFIG", "RESULT", "REPORT", "MODELS"):
        path = ROOT / {"CONFIG": "configs", "RESULT": "results", "REPORT": "reports", "MODELS": "models"}[attribute]
        setattr(r, attribute, path)
        path.mkdir(parents=True, exist_ok=True)


def recover_deployment_preflight():
    for status in r.RESULT.glob("*/status.json"):
        state = r.read(status)
        if (state["status"] == "FAILED" and state["identity"]["stage"] == "deployment"
                and state.get("error") == "name 'application_training_rows' is not defined"):
            attempt = status.parent / state["attempt"]
            assert attempt.is_dir() and not any(attempt.iterdir())
            preserved = status.parent / ("failed-before-fit-" + state["attempt"] + ".json")
            assert not preserved.exists()
            status.rename(preserved)


def relative(path):
    return Path(path).relative_to(PROJECT).as_posix()


def verified_package(path):
    files = r.read(path / "SHA256.json")
    for name, sha in files.items():
        assert digest(path / name) == sha, (path, name)
    return files


def protected_sources():
    proof_path = ROOT / "protected.json"
    if not proof_path.exists():
        proof = r.read(PROJECT / "configs/regression_v3/protected.json")
        for parent in ("configs", "regression/models", "regression/results", "regression/scripts",
                       "regression/plots", "reports"):
            for path in (PROJECT / parent / "regression_v3").rglob("*"):
                if path.is_file():
                    proof[str(path)] = digest(path)
        atomic_json(proof_path, proof)
    proof = r.read(proof_path)
    for path, sha in proof.items():
        assert digest(path) == sha, path
    return len(proof)


def check_archive(purpose, task, selected):
    path = OLD_MODELS / purpose / task.target
    files = verified_package(path)
    metadata = r.read(path / "metadata.json")
    assert r.read(path / "selection.json") == selected
    for name in ("algorithm", "params", "representation", "preprocessing", "decay", "reference"):
        assert metadata["candidate"][name] == selected["candidate"][name], (name, path)
    assert metadata["dataset_sha256"] == task.group["dataset_sha256"]
    assert metadata["feature_order"] == selected["feature_order"] == list(task.schema.features)
    assert metadata["selection_sha256"] == files["selection.json"]
    cutoff = task.test.cutoff if purpose == "evaluation" else task.item["deployment"]["model_fit_cutoff"]
    assert str(metadata["fit_cutoff"]).split("T")[0] == cutoff
    assert metadata["early_stopping"]["iterations"] == selected["fixed_iterations"]
    return {"path": relative(path), "sha256": files["pipeline.joblib"],
            "manifest_sha256": digest(path / "SHA256.json"), "cutoff": cutoff}


def development_records(task, label, rows):
    reports = r.read(Path(__file__).resolve().parent / (
        "saf_ml_karsilastirma_daily-minimum.json" if task.tag == "daily-minimum" else "saf_ml_karsilastirma.json"))
    match, = [entry for entry in reports if entry["task"] == task.tag]
    official_name = "V2-" + label if task.res == "monthly" else label
    record, = [row for row in match["records"] if row["candidate"] == official_name]
    assert match["winner"] == official_name
    if task.res == "monthly":
        selected = r.read(PROJECT / "configs/monthly_v2" / f"selection-{task.target}.json")
        assert selected["winner"] == label and selected["data_hash"] == task.group["dataset_sha256"]
        spec = selected["candidate"]
        assert spec["params"] == record["parameters"]
        monthly = {purpose: check_archive(purpose, task, selected) for purpose in ("evaluation", "deployment")}
        saved = pd.read_csv(PROJECT / "reports/monthly_v2/ana_dogrulama.csv")
        validation, = saved.loc[saved.target.eq(task.target) & saved.model.eq(label)
                                & saved.stage.eq("validation-accessible"), "primary"]
        assert np.isclose(validation, record["validation"]["own"]["primary"])
        return spec, selected["fixed_iterations"], [], monthly, record
    proof = []
    specs = []
    folds = []
    for row in rows.itertuples():
        state_path = OLD_RESULTS / row.id / "status.json"
        state = r.read(state_path)
        key = state["identity"]
        assert key["tag"] == task.tag and key["stage"] == row.stage and key["data"] == task.group["dataset_sha256"]
        path = Journal(OLD_RESULTS, key).completed()
        assert path is not None and state["experiment_id"] == row.id and path.name == Path(row.path).name
        meta = r.read(path / "metadata.json")
        spec = meta["spec"]
        expected = list(task.schema.features) + [entry[0] for entry in spec["ratios"]]
        assert meta["label"] == label and meta["feature_order"] == expected
        assert spec["algorithm"] == "lightgbm" and spec["representation"] == "residual"
        assert spec["params"] == record["parameters"]
        assert spec["reference"] == task.base == record["reference"]
        assert key["spec"] == spec and meta["dataset_sha256"] == task.group["dataset_sha256"]
        preds = pd.read_csv(path / "predictions.csv", usecols=["fold", "evaluation", "target_available_at"])
        fold = next(fold for fold in (*task.folds, task.validation) if fold.name == row.fold)
        assert preds.fold.eq(fold.name).all() and preds.evaluation.eq(row.stage).all()
        assert meta["fit_cutoff"] == fold.cutoff == meta["proof"]["fit_cutoff"]
        assert pd.Timestamp(meta["proof"]["first_evaluation_origin"]) >= pd.Timestamp(fold.cutoff)
        assert pd.to_datetime(preds.target_available_at).le(pd.Timestamp(
            task.development if row.stage == "cv" else task.selection)).any()
        proof.append({"fold": row.fold, "stage": row.stage, "status": relative(state_path),
                      "status_sha256": digest(state_path), "prediction_sha256": state["files"]["predictions.csv"],
                      "iterations": meta["early_stopping"]["iterations"], "fit_cutoff": fold.cutoff})
        specs.append(spec)
        if row.stage == "cv":
            folds.append(row.fold)
    assert len(specs) == 4 and all(spec == specs[0] for spec in specs)
    assert set(folds) == {fold.name for fold in task.folds}
    chosen = specs[0]["fixed"] or int(np.median([x["iterations"] for x in proof if x["stage"] == "cv"]))
    assert chosen > 0
    return specs[0], chosen, proof, {}, record


def freeze(tasks):
    gate_file = r.CONFIG / "freeze_sha256.json"
    rows = pd.read_csv(OLD_REPORTS / "fits.csv")
    choices = {}
    for task in tasks:
        label = RECIPES[task.tag]
        selected_rows = rows.loc[rows.task.eq(task.tag) & rows.label.eq(label)
                                 & rows.stage.isin(["cv", "validation"]) & rows.status.eq("completed")]
        spec, fixed, proof, existing, scores = development_records(task, label, selected_rows)
        active_source = Path(task.group["data_path"])
        assert digest(active_source) == task.group["dataset_sha256"]
        record = {"tag": task.tag, "candidate": label, "specs": {label: spec}, "rule": s.rep(label),
                  "fixed_iterations": {label: fixed}, "source_hash": task.group["dataset_sha256"],
                  "data_version": "burak-17.1", "data_path": relative(active_source),
                  "feature_order": list(task.schema.features) + [x[0] for x in spec.get("ratios", [])],
                  "historical_fold": r.asdict(task.test), "deployment": task.item["deployment"],
                  "cv_selection_cutoff": task.development, "validation_selection_cutoff": task.selection,
                  "development_records": proof, "development_metrics": {k: scores[k] for k in ("cv", "validation")},
                  "existing_packages": existing, "scope": "E0", "correction_policy": "raw"}
        file = r.CONFIG / f"{task.tag}.json"
        if gate_file.exists():
            assert r.read(file) == record, file
        else:
            atomic_json(file, record)
        choices[file.name] = digest(file)
    if not gate_file.exists():
        atomic_json(gate_file, {"choices": choices, "calibration": {}, "frozen_at": datetime.now(timezone.utc).isoformat()})
    gate = r.read(gate_file)
    assert gate["choices"] == choices
    return gate


def reload_package(path):
    files = verified_package(path)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(PROJECT), PYTHONDONTWRITEBYTECODE="1")
    code = ("from pathlib import Path; import joblib,numpy as np,pandas as pd; "
            "f=Path('reload_input.parquet'); "
            "x=pd.read_parquet(f if f.exists() else 'reload_sample.parquet'); "
            "m=joblib.load('pipeline.joblib'); p=m.predict(x); assert np.isfinite(p).any(); "
            "np.testing.assert_allclose(p,np.load('reload_expected.npy'),equal_nan=True)")
    subprocess.run([sys.executable, "-B", "-c", code], cwd=path, env=env, check=True)
    return files["pipeline.joblib"]


def fit_task(task, choice):
    task.load()
    label = choice["candidate"]
    spec = choice["specs"][label]
    fixed = choice["fixed_iterations"][label]
    packs, records = {}, []
    for purpose, fold, stage in (("evaluation", task.test, "final_test"), ("deployment", None, "deployment")):
        data, metadata, path = s.experiment(task, label, spec, fold, stage, fixed=fixed)
        model = joblib.load(path / "pipeline.joblib")
        assert list(model.feature_order) == choice["feature_order"]
        _, evaluation, _ = split_fold(task.frame, task.schema, task.test, task.policy, validated=True) if fold else (None, task.frame.tail(512), None)
        reference = {"baseline_reference": task.base, "baseline_seasonal": task.seasonal}
        wrapper = ForecastSystem(s.rep(label), {label: (model, spec | {"features": list(model.feature_order)})},
                                 list(task.schema.features), task.item["deployment"]["last_known_source_date"],
                                 reference, task.frame[task.schema.series].dropna().unique())
        bundle = finish.package(task, choice, purpose, wrapper, {label: metadata}, evaluation.head(256))
        output = Path(bundle["folder"])
        new_meta = r.read(output / "metadata.json")
        new_meta["model_version"] = f"final-e0-saf-ml-{task.tag}"
        new_meta["raw_tl_kg"] = True
        new_meta["native_fits"] = metadata["native_fits"]
        atomic_json(output / "metadata.json", new_meta)
        atomic_json(output / "SHA256.json", {file.name: digest(file) for file in output.iterdir()
                                             if file.is_file() and file.name != "SHA256.json"})
        packs[purpose] = {"path": f"regression/models/final_e0_ml/{purpose}/{task.tag}", "sha256": bundle["sha256"],
                          "manifest_sha256": digest(output / "SHA256.json"), "cutoff": metadata["fit_cutoff"]}
        records.append({"task": task.tag, "phase": purpose, "fits": metadata["native_fits"],
                        "seconds": metadata["seconds"], "iterations": metadata["early_stopping"]["iterations"],
                        "n": metadata["training_n"], "start": metadata["started"], "end": metadata["finished"]})
        if fold:
            test = r.rowset(data)
    task.frame = None
    return test, packs, records


def historical(task, frame, v1, catalog):
    assert len(frame) == len(v1) and frame.index.difference(v1.index).empty
    x = v1.reindex(frame.index)
    mask = x.actual.notna()
    np.testing.assert_allclose(x.actual[mask], frame.actual[mask])
    frame = frame.assign(V1=x.prediction)
    denominator = len(v1)
    methods = {"Saf E0 ML": "prediction", "V1 saf ML": "V1", **r.CHANNEL}
    totals, horizons, groups = [], [], []
    scopes = {}
    for scope, columns in (("V1 ve E0 ortak", ["prediction", "V1"]), ("Dört yöntem ortak", list(methods.values()))):
        scopes[scope] = frame.loc[np.isfinite(frame[["actual", *columns]]).all(axis=1)]
    for title, col in methods.items():
        own = v1 if col == "V1" else frame
        score = r.score(own, task.res, "prediction" if col == "V1" else col)
        totals.append(dict(task=task.tag, scope="Kendi kapsamı", model=title, coverage=score["n"]/denominator, **score))
        for scope, data in scopes.items():
            if scope == "V1 ve E0 ortak" and title in r.CHANNEL:
                continue
            score = r.score(data, task.res, col)
            totals.append(dict(task=task.tag, scope=scope, model=title, coverage=score["n"]/denominator, **score))
        if col != "prediction":
            continue
        for scope, data in {"Kendi kapsamı": frame, **scopes}.items():
            clean = data.loc[np.isfinite(data.prediction)].reset_index().join(catalog, on="series_id")
            for horizon, part in clean.groupby("horizon"):
                horizons.append(dict(task=task.tag, scope=scope, horizon=horizon, **r.regression_metrics(
                    part.actual, part.prediction, part.series_id)))
            for dimension in ("series_id", "product_name", "category"):
                for name, part in clean.groupby(dimension, dropna=False):
                    groups.append(dict(task=task.tag, scope=scope, dimension=dimension, value=name,
                                        **r.regression_metrics(part.actual, part.prediction, part.series_id)))
    frame.reset_index().to_csv(r.REPORT / f"{task.tag}_tarihsel_tahminler.csv", index=False)
    return totals, horizons, groups


def main():
    configure()
    start = ROOT / "started.json"
    with serial_lock(ROOT):
        recover_deployment_preflight()
        if not start.exists():
            atomic_json(start, {"time": datetime.now(timezone.utc).isoformat()})
        items = r.read(r.INPUT / "adapter/final_manifest.json")["tasks"]
        tasks = [r.Task(item) for item in items]
        protected = protected_sources()
        gate = freeze(tasks)
        r.log(f"Altı saf E0 seçimi SHA-256 ile sabitlendi. {gate['frozen_at']}")
        totals, horizons, groups, fits, bundles = [], [], [], [], []
        catalog = pd.read_csv(r.INPUT / "source/product_coverage_report.csv",
                              usecols=["series_id", "product_name"]).set_index("series_id")
        assert catalog.index.is_unique
        for task in tasks:
            choice = r.read(r.CONFIG / f"{task.tag}.json")
            if task.res == "monthly":
                test = finish.archived_test(task, "V2")
                packs = choice["existing_packages"]
                performance = pd.read_csv(PROJECT / "reports/monthly_v2/tarihsel_test.csv")
                expected = performance.loc[performance.target.eq(task.target) & performance.stage.eq("tam")
                                           & ~performance.model.eq("V1")].iloc[0]
                for key in ("mae", "rmse", "r2", "macro_mae", "primary"):
                    assert np.isclose(r.score(test, task.res)[key], expected[key]), (task.tag, key)
            else:
                test, packs, fit_records = fit_task(task, choice)
                fits.extend(fit_records)
                r.csv("fit_kaydi", fits)
            v1 = finish.archived_test(task, "V1")
            t, h, g = historical(task, test, v1, catalog)
            totals.extend(t)
            horizons.extend(h)
            groups.extend(g)
            bundles.append({"task": task.tag, "candidate": choice["candidate"], "packages": packs,
                            "selection_sha256": gate["choices"][f"{task.tag}.json"]})
            r.csv("tarihsel_sonuclar", totals)
            r.csv("vade_sonuclari", horizons)
            r.csv("urun_kategori_sonuclari", groups)
            r.log(f"{task.tag} tarihsel karşılaştırması hazır.")
            del test, v1
            gc.collect()
        for entry in bundles:
            for purpose, pack in entry["packages"].items():
                folder = PROJECT / pack["path"] if entry["task"].startswith("monthly") else r.MODELS / purpose / entry["task"]
                assert reload_package(folder) == pack["sha256"]
                pack["reload"] = "passed"
        assert len(fits) == 8 and sum(x["fits"] for x in fits) == 8
        manifest = {"models": bundles, "scope": "E0_saf_ml", "frozen_at": gate["frozen_at"],
                    "freeze_sha256": digest(r.CONFIG / "freeze_sha256.json")}
        atomic_json(r.MODELS / "manifest.json", manifest)
        assert protected_sources() == protected
        actual = (datetime.now(timezone.utc) - datetime.fromisoformat(r.read(start)["time"])).total_seconds()
        atomic_json(r.REPORT / "tamamlandi.json", {"native_fits": 8, "elapsed_seconds": actual,
                                                  "model_count": 6, "reloaded_packages": 12,
                                                  "protected_files": protected})
        r.log("Dört tarihsel refit, dört deployment refiti ve 12 paket kontrolü tamamlandı.")


if __name__ == "__main__":
    main()
