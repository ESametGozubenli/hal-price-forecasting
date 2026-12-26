"""Checkpointed E-FX experiment, using the audited E1 columns and frozen E0 recipes."""
from dataclasses import replace
from datetime import datetime, timezone
import gc
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from common.splitting.temporal import split_fold
from common.training.artifacts import digest
from common.training.checkpoints import Journal, atomic_json, serial_lock
import final_e0_ml as pure
import finish
import run as r
import study as s
from v3_system import ForecastSystem

P = r.PROJECT
ROOT = Path(__file__).resolve().parent / "external_fx_work"
BASE = P / "configs/final_e0_ml"
AUDIT = P / "reports/external_factors_audit"
E0_REPORT = P / "reports/final_e0_ml"
STAGES = ("cv", "validation", "final_test")


def configure():
    r.OUTPUT = ROOT
    s.application_training_rows = r.application_training_rows
    for attr, name in (("CONFIG", "configs"), ("RESULT", "results"), ("MODELS", "models"),
                       ("REPORT", "reports")):
        path = ROOT / name
        path.mkdir(parents=True, exist_ok=True)
        setattr(r, attr, path)


def protected():
    file = ROOT / "protected.json"
    if not file.exists():
        prior = r.read(P / "configs/regression_v3/protected.json")
        for directory in (BASE, E0_REPORT, P / "regression/models/final_e0_ml", AUDIT,
                          P / "regression/models/regression_v3", P / "configs/regression_v3"):
            for path in directory.rglob("*"):
                if path.is_file():
                    prior[str(path)] = digest(path)
        for path in (*((r.INPUT / "source").glob("external_*.parquet")), P / "data/common/hal_fiyatlari_clean.csv"):
            prior[str(path)] = digest(path)
        atomic_json(file, prior)
    inventory = r.read(file)
    for path, sha in inventory.items():
        assert digest(path) == sha, path
    return len(inventory)


def source_gate():
    proof = r.read(ROOT / "source_check.json")
    comparison = pd.read_csv(ROOT / "tcmb_bulten_karsilastirma.csv")
    assert len(comparison.loc[comparison.local_gap]) == 129
    assert proof["gaps"] == {"HTTP 404": 128}, proof
    assert proof["boundary"] == ["2026-10-26"], proof
    end = comparison.loc[comparison.date.eq(proof["boundary"][0])]
    assert len(end) == 1 and end.status.iloc[0] in {"verified_xml", "HTTP 404"}
    eligible = {}
    for factor in ("USD", "EUR"):
        series = proof[factor]
        if series["matches"] != series["compared"] or series["compared"] < 22:
            continue
        dates = comparison.loc[comparison[f"{factor}_matches"].eq(True), "date"]
        if len({day[:4] for day in dates}) >= 9 and dates.min() <= "2016-01-15" and dates.max() >= "2026-10-01":
            eligible[factor] = series
    assert eligible, proof
    audit = pd.read_csv(AUDIT / "rolling_eslesmeleri.csv")
    assert audit.loc[audit.grup.isin(eligible), ["uyuşmayan", "dosyada_eksik_hesapta_dolu"]].eq(0).all().all()
    scope = "E-FX" if len(eligible) == 2 else "E-FX-" + next(iter(eligible))
    return scope, eligible


def fx_inputs(eligible):
    features = r.read(r.INPUT / "source/feature_schema.json")["resolutions"]
    all_data = {}
    for resolution in r.PHASES:
        fields = [name for name in features[resolution]["experiments"]["E1"]["external_X"]
                  if name[:3].upper() in eligible]
        lookup = r.INPUT / "source" / f"external_{resolution}.parquet"
        columns = ["reference_date", "fx_observation_date", "fx_available_date", *fields]
        frame = pd.read_parquet(lookup, columns=columns).set_index("reference_date", verify_integrity=True)
        source = pd.to_datetime(frame.fx_observation_date)
        available = pd.to_datetime(frame.fx_available_date)
        assert (available-source).dt.days.eq(1).all()
        assert (available <= frame.index).all()
        for factor in eligible:
            name = factor.lower()
            assert frame[f"{name}_try"].gt(0).all()
            assert frame[f"{name}_data_age_days"].eq((frame.index - source).dt.days).all()
        assert all(pd.api.types.is_numeric_dtype(frame[key]) for key in fields)
        assert not np.isinf(frame[fields].to_numpy()).any()
        traces = frame[["fx_observation_date", "fx_available_date"]].assign(
            source="TCMB gösterge döviz satış", valid=True, age_days=(frame.index - source).dt.days)
        traces.to_csv(r.REPORT / f"{resolution}_kur_erisimi.csv", encoding="utf-8-sig")
        all_data[resolution] = (fields, frame[fields], lookup)
    return all_data


def choices(tasks, experiment, fx):
    frozen = r.read(BASE / "freeze_sha256.json")
    source_hash = digest(ROOT / "tcmb_bulten_karsilastirma.csv")
    allowlist = {}
    decisions = {}
    for task in tasks:
        selected_file = BASE / f"{task.tag}.json"
        assert digest(selected_file) == frozen["choices"][selected_file.name]
        old = r.read(selected_file)
        name = old["candidate"]
        spec = dict(old["specs"][name])
        if task.res == "monthly":
            spec["n_jobs"] = spec.pop("jobs")
            spec["ratios"] = []
            spec.pop("name")
            spec.pop("stage")
        fields, table, source = fx[task.res]
        assert old["feature_order"] == list(task.schema.features) + [x[0] for x in spec["ratios"]]
        assert not set(fields) & set(old["feature_order"])
        label = f"{experiment}-{name}"
        decisions[task.tag] = {"tag": task.tag, "candidate": label, "source_e0": old,
                               "specs": {label: spec}, "rule": s.rep(label),
                               "fixed_iterations": {label: old["fixed_iterations"][name]},
                               "scope": experiment, "source_hash": old["source_hash"]}
        allowlist[task.tag] = {"label": label, "base_features": old["feature_order"],
                               "external_features": {key: str(table[key].dtype) for key in fields},
                               "parquet_sha256": digest(source), "tcmb_comparison_sha256": source_hash,
                               "columns": list(task.schema.features) + fields + [x[0] for x in spec["ratios"]]}
    path = r.CONFIG / "feature_allowlist.json"
    if path.exists():
        assert r.read(path) == allowlist
    else:
        atomic_json(path, allowlist)
    return decisions


def attach(task, fx):
    fields, table, _ = fx[task.res]
    keys = task.frame[task.schema.origin]
    assert keys.isin(table.index).all()
    for field in fields:
        values = keys.map(table[field])
        if field in task.frame:
            np.testing.assert_allclose(task.frame[field], values, equal_nan=True)
        task.frame[field] = values
    task.schema = replace(task.schema, numeric=tuple(task.schema.numeric) + tuple(fields),
                          feature_order=tuple(task.schema.features) + tuple(fields))
    task.schema.check()


def recover_schema_preflight():
    for status in r.RESULT.glob("*/status.json"):
        record = r.read(status)
        if (record["status"] == "FAILED" and record["identity"]["stage"] == "final_test"
                and record.get("error") == "Özellik sırası izin listesiyle uyuşmuyor"):
            old = status.parent / record["attempt"]
            assert old.is_dir() and not any(old.iterdir())
            preserved = status.parent / f"failed-before-fit-{record['attempt']}.json"
            assert not preserved.exists()
            status.rename(preserved)


def e0_entries(task, choice):
    source = choice["source_e0"]
    raw = source["development_records"] if task.res != "monthly" else r.read(
        E0_REPORT / "aylik_gelistirme_dogrulamasi.json")[task.tag]
    entries = {}
    for entry in raw:
        path = P / entry.get("status", entry.get("file"))
        assert digest(path) == entry.get("status_sha256", entry.get("sha256"))
        state = r.read(path)
        assert state["files"]["predictions.csv"] == entry.get("prediction_sha256", entry.get("predictions_sha256"))
        folder = Journal(path.parent.parent, state["identity"]).completed()
        assert folder is not None
        meta = r.read(folder / "metadata.json")
        assert meta.get("label", meta.get("candidate", {}).get("name")) == source["candidate"]
        assert meta["dataset_sha256"] == source["source_hash"]
        entries[entry["fold"]] = (folder / "predictions.csv", meta)
    assert len(entries) == 4
    return entries


def scored(task, stage, before, after):
    matched_e0, matched_fx = r.common(before, after)
    assert len(matched_fx)
    nfold = 3 if stage == "cv" else 1
    for frame in (matched_e0, matched_fx):
        sizes = frame.reset_index().groupby("fold").horizon.nunique()
        assert len(sizes) == nfold and sizes.eq(r.MAX_H[task.res]).all()
    np.testing.assert_allclose(matched_e0.baseline_reference, matched_fx.baseline_reference, equal_nan=True)
    np.testing.assert_allclose(matched_e0.baseline_seasonal, matched_fx.baseline_seasonal, equal_nan=True)
    values = []
    for scope, rows in (("kendi", {"E0": before, "E-FX": after}),
                        ("ikili ortak", {"E0": matched_e0, "E-FX": matched_fx})):
        for label, frame in rows.items():
            score = r.score(frame, task.res)
            values.append({"task": task.tag, "stage": stage, "scope": scope, "model": label,
                           "coverage": score["n"]/len(before), **score})
    valid = np.isfinite(matched_fx[["baseline_reference", "baseline_seasonal"]]).all(axis=1)
    for name, frame, column in (("E0", matched_e0, "prediction"), ("E-FX", matched_fx, "prediction"),
                                ("Naive", matched_fx, "baseline_reference"), ("Seasonal Naive", matched_fx, "baseline_seasonal")):
        score = r.score(frame.loc[valid], task.res, column)
        values.append({"task": task.tag, "stage": stage, "scope": "dörtlü ortak", "model": name,
                       "coverage": score["n"]/len(before), **score})
    return values, matched_e0, matched_fx


def development(task, choice, fx):
    old = e0_entries(task, choice)
    task.load()
    attach(task, fx)
    label = choice["candidate"]
    spec = choice["specs"][label]
    values = []
    reused = 0
    for stage, folds, cutoff in (("cv", task.folds, task.development), ("validation", [task.validation], task.selection)):
        before, after = [], []
        for fold in folds:
            path, old_meta = old[fold.name]
            actual, meta, _ = s.experiment(task, label, spec, fold, stage)
            assert meta["training_n"] == old_meta.get("training_n", old_meta.get("training_rows"))
            assert meta["fit_cutoff"] == old_meta["fit_cutoff"]
            assert (meta["early_stopping"]["status"] == old_meta["early_stopping"]["status"]
                    or {meta["early_stopping"]["status"], old_meta["early_stopping"]["status"]} ==
                    {"fixed", "fixed_from_development"}), (task.tag, meta["early_stopping"], old_meta["early_stopping"])
            archived = pd.read_csv(path, dtype={"series_id": "string"})
            actual_set, old_set = r.rowset(actual), r.rowset(archived)
            assert len(actual_set) == len(old_set) and actual_set.index.difference(old_set.index).empty
            before.append(archived)
            after.append(actual)
            reused += 1
        rows, _, _ = scored(task, stage, r.rowset(pd.concat(before), cutoff), r.rowset(pd.concat(after), cutoff))
        values.extend(rows)
    task.frame = None
    return values, reused


def freeze(decisions, metrics):
    choices_hash = {}
    for task, choice in decisions.items():
        frame = pd.DataFrame(metrics)
        pairs = frame.loc[frame.task.eq(task) & frame.scope.eq("ikili ortak")].pivot(
            index="stage", columns="model", values="primary")
        gains = 100*(pairs["E0"]-pairs["E-FX"])/pairs["E0"]
        fixed = choice | {"development_decision": bool(gains["validation"] > 1 and gains["cv"] >= -1),
                          "cv_gain_pct": float(gains["cv"]), "validation_gain_pct": float(gains["validation"]),
                          "policy": "Ana doğrulama >%1 iyileşme ve CV bozulması en çok %1. Yakınlıkta E0.",
                          "allowlist_sha256": digest(r.CONFIG / "feature_allowlist.json")}
        path = r.CONFIG / f"{task}.json"
        if path.exists():
            assert r.read(path) == fixed
        else:
            atomic_json(path, fixed)
        choices_hash[path.name] = digest(path)
    gate = r.CONFIG / "freeze_sha256.json"
    if not gate.exists():
        atomic_json(gate, {"choices": choices_hash, "calibration": {}, "frozen_at": datetime.now(timezone.utc).isoformat()})
    assert r.read(gate)["choices"] == choices_hash


def packet(task, choice, purpose, model, meta, sample):
    name = choice["candidate"]
    spec = choice["specs"][name]
    wrapper = ForecastSystem(s.rep(name), {name: (model, spec | {"features": list(model.feature_order)})},
                             list(task.schema.features), task.item["deployment"]["last_known_source_date"],
                             {"baseline_reference": task.base, "baseline_seasonal": task.seasonal},
                             task.frame[task.schema.series].dropna().unique())
    bundle = finish.package(task, choice, purpose, wrapper, {name: meta}, sample)
    folder = Path(bundle["folder"])
    saved = r.read(folder / "metadata.json")
    saved.update(model_version=f"external-fx-{task.tag}", fx_policy="Europe/Istanbul 00:00; TCMB +1 calendar day",
                 external_dependencies=["TCMB gösterge döviz satış"], source_data=choice["source_e0"]["data_version"])
    atomic_json(folder / "metadata.json", saved)
    atomic_json(folder / "fx_allowlist.json", r.read(r.CONFIG / "feature_allowlist.json")[task.tag])
    atomic_json(folder / "SHA256.json", {f.name: digest(f) for f in folder.iterdir() if f.is_file() and f.name != "SHA256.json"})
    assert pure.reload_package(folder) == bundle["sha256"]
    bundle["folder"] = str(P / "regression/models/external_fx" / purpose / task.tag)
    return bundle


def history(task, fx):
    task.load()
    attach(task, fx)
    choice = r.read(r.CONFIG / f"{task.tag}.json")
    label = choice["candidate"]
    spec = choice["specs"][label]
    fixed = choice["fixed_iterations"][label]
    data, meta, folder = s.experiment(task, label, spec, task.test, "final_test", fixed=fixed)
    current = r.rowset(data)
    e0_file = E0_REPORT / f"{task.tag}_tarihsel_tahminler.csv"
    old = r.rowset(pd.read_csv(e0_file, dtype={"series_id": "string"}))
    assert current.index.difference(old.index).empty and len(current) == len(old)
    rows, paired_old, paired_fx = scored(task, "final_test", old, current)
    _, evaluation, _ = split_fold(task.frame, task.schema, task.test, task.policy, validated=True)
    bundles = [packet(task, choice, "evaluation", joblib.load(folder/"pipeline.joblib"), meta, evaluation.head(256))]
    if choice["development_decision"]:
        _, meta, folder = s.experiment(task, label, spec, None, "deployment", fixed=fixed)
        bundles.append(packet(task, choice, "deployment", joblib.load(folder/"pipeline.joblib"), meta, task.frame.tail(512)))
    task.frame = None
    current.reset_index().to_csv(r.REPORT / f"{task.tag}_tarihsel_tahminler.csv", index=False)
    return rows, bundles, (paired_old, paired_fx)


def group_scores(task, pairs, catalog):
    rows = []
    for method, frame in zip(("E0", "E-FX"), pairs):
        frame = frame.reset_index().join(catalog, on="series_id")
        for kind in ("horizon", "series_id", "product_name", "category"):
            for label, group in frame.groupby(kind, dropna=False):
                rows.append(dict(task=task.tag, model=method, dimension=kind, label=label,
                                 **r.regression_metrics(group.actual, group.prediction, group.series_id)))
    return rows


def midpoint(paired):
    results = []
    for res in r.PHASES:
        minimum, maximum = paired[f"{res}-minimum"], paired[f"{res}-maximum"]
        ids = minimum[0].index.intersection(maximum[0].index)
        assert len(ids)
        for i, model in enumerate(("E0", "E-FX")):
            aa, bb = minimum[i].loc[ids], maximum[i].loc[ids]
            prices, check = finish.pairs(aa, bb, "clip_and_order")
            prices.to_csv(r.REPORT / f"{res}_{model}_min_max_midpoint.csv", index=False)
            for variant in ("predicted_midpoint", "corrected_midpoint"):
                results.append(dict(resolution=res, model=model, treatment=variant,
                                    **r.regression_metrics(prices.actual_midpoint, prices[variant], prices.series_id),
                                    consistency=str(check)))
    return results


def main():
    configure()
    with serial_lock(ROOT):
        protection = protected()
        experiment, eligible = source_gate()
        fx = fx_inputs(eligible)
        tasks = [r.Task(item) for item in r.read(r.INPUT/"adapter/final_manifest.json")["tasks"]]
        tasks.sort(key=lambda task: task.tag != "daily-maximum")
        selection = choices(tasks, experiment, fx)
        checks = []
        ledger = []
        if (r.CONFIG/"freeze_sha256.json").exists():
            gate = r.read(r.CONFIG/"freeze_sha256.json")
            saved = pd.read_csv(r.REPORT/"gelistirme.csv")
            assert set(saved.task) == set(selection) and set(saved.stage) == {"cv", "validation"}
            for task in tasks:
                name = f"{task.tag}.json"
                path = r.CONFIG/name
                assert digest(path) == gate["choices"][name]
                frozen = r.read(path)
                assert all(frozen[k] == v for k, v in selection[task.tag].items())
                e0_entries(task, selection[task.tag])
                completed = [r.read(status) for status in r.RESULT.glob("*/status.json")]
                phase = [x for x in completed if x["identity"]["tag"] == task.tag
                         and x["identity"]["stage"] in {"cv", "validation"}]
                assert len(phase) == 4 and all(x["status"] == "COMPLETED" for x in phase)
                assert all(Journal(r.RESULT, x["identity"]).completed() is not None for x in phase)
                ledger.append({"task": task.tag, "E0_gelistirme_reused": 4})
        else:
            for task in tasks:
                rows, count = development(task, selection[task.tag], fx)
                checks.extend(rows)
                ledger.append({"task": task.tag, "E0_gelistirme_reused": count})
                r.csv("gelistirme", checks)
                r.log(f"{task.tag} karşılaştırması tamamlandı.")
                gc.collect()
            freeze(selection, checks)
        recover_schema_preflight()
        comparisons, bundles, grouped, price_pairs = [], [], [], {}
        catalog = pd.read_csv(r.INPUT/"source/product_coverage_report.csv", usecols=["series_id","product_name"]).set_index("series_id")
        for item in [task.item for task in tasks]:
            task = r.Task(item)
            rows, packages, pairs = history(task, fx)
            comparisons.extend(rows)
            bundles.extend(packages)
            price_pairs[task.tag] = pairs
            grouped.extend(group_scores(task, pairs, catalog))
            r.csv("tarihsel", comparisons)
            r.csv("vade_urun_kategori", grouped)
            gc.collect()
        r.csv("midpoint", midpoint(price_pairs))
        states = [r.read(f) for f in r.RESULT.glob("*/status.json")]
        assert all(state["status"] == "COMPLETED" for state in states)
        metas = [r.read(r.RESULT/state["experiment_id"]/state["attempt"]/"metadata.json") for state in states]
        r.csv("egitim_kaydi", [{"task": x["identity"]["tag"], "stage": x["identity"]["stage"],
                                "fold": x["identity"]["split"], "status": x["status"],
                                "id": x["experiment_id"]} for x in states])
        assert protected() == protection
        atomic_json(r.MODELS/"manifest.json", {"packages": bundles, "scope": experiment})
        elapsed = (datetime.now(timezone.utc)-datetime.fromisoformat((ROOT/"started_utc.txt").read_text())).total_seconds()
        atomic_json(r.REPORT/"complete.json", {"stages": pd.Series([x["identity"]["stage"] for x in states]).value_counts().to_dict(),
                     "native_fits": sum(m["native_fits"] for m in metas), "protected": protection, "seconds": elapsed,
                     "development_e0_reused": sum(x["E0_gelistirme_reused"] for x in ledger), "test_e0_reused": 6,
                     "control_fits": 0, "scope": experiment})


if __name__ == "__main__":
    main()
