"""Windows E0 classification improvement runner. All reads are development-only."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
import argparse
import hashlib
import json
import math
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import joblib
import numpy as np
import pandas as pd
import psutil

HERE = Path(__file__).resolve().parent
PROJECT = next((p for p in HERE.parents if (p / "common/training").is_dir()),
               Path(os.environ.get("HAL_ML_PROJECT", str(Path(__file__).resolve().parents[2]))))
sys.path.insert(0, str(PROJECT))
from common.data.dataset import DatasetSchema, select_features
from common.preprocessing.pipeline_factory import build_preprocessing_pipeline
from common.splitting.temporal import validate_windows
from common.training.early_stopping import inner_split, choose_iterations, ITERATIONS
from common.training.hyperparameters import settings, profiles
from common.training.model_registry import create_model
from sklearn.exceptions import ConvergenceWarning

E0 = PROJECT / "classification/e0_resul_v17"
RUN = PROJECT / "classification/runs/v2"
REPORT = PROJECT / "reports/classification_v2/SINIFLANDIRMA_V2_IYILESTIRME_RAPORU.md"
CONFIG = HERE / "improvement_config.json" if (HERE / "improvement_config.json").exists() else PROJECT / "configs/classification_v2/improvement_config.json"
FOLDS = ("cv_fold_1", "cv_fold_2", "cv_fold_3")
MAIN = "final_validation"
LIBS = ("numpy", "pandas", "pyarrow", "scikit-learn", "lightgbm", "xgboost", "catboost", "joblib", "psutil")
SCORE_EPS = 1e-12


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for i in range(5):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 4:
                raise
            time.sleep(.05)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def token(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def at(sec=None):
    return datetime.fromtimestamp(time.time() if sec is None else sec, timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paths(res, algo, fold):
    return E0 / "run" / ("models" if fold == MAIN else "cv") / res / fold / algo


def config():
    c = read(CONFIG)
    require((c["budget_seconds"], c["report_reserve_seconds"], c["max_base_fits"], c["max_new_validation_recipes"]) ==
            (7200, 300, 44, 2), "Zaman ve fit sınırları beklenen kapsamla uyuşmuyor")
    require(c["ensemble_alphas"] == [.25, .5, .75] and 1000 <= c["logistic_max_iter"] <= 2000,
            "Geçersiz sınırlı V2 profili")
    require(c["decision_grid"] == {"start_tenths": 5, "end_tenths": 20}, "Geçersiz karar grid'i")
    return c


def process_identity(pid):
    try:
        p = psutil.Process(pid)
        return {"pid": pid, "creation_epoch": p.create_time(), "creation_time": at(p.create_time()),
                "cmdline": p.cmdline(), "cwd": p.cwd(), "exe": p.exe(), "ppid": p.ppid()}
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        return None


def same_process(info):
    if not info:
        return False
    current = process_identity(info["pid"])
    return bool(current and abs(current["creation_epoch"] - info["creation_epoch"]) < .02
                and current["cmdline"] == info["cmdline"])


def features(res):
    return read(E0 / "integration.json")[res]["features"]


def candidate(res, name, **updates):
    return dict(resolution=res, name=name, algorithm=config()["model_pairs"][res][0],
                class_weight="none", params={}, fx=False) | updates


def schema_for(res, extra=()):
    algo = config()["model_pairs"][res][0]
    f = read(paths(res, algo, MAIN) / "feature_schema.json")
    for k in ("numeric", "categorical", "feature_order", "keys", "metadata", "forbidden"):
        f[k] = tuple(f[k])
    s = DatasetSchema(**f)
    require(s.features == tuple(features(res)), "E0 özellik listesi uyuşmuyor")
    if extra:
        s = replace(s, numeric=(*s.numeric, *extra), feature_order=(*s.features, *extra))
    s.check()
    return s


def data_file(res):
    return E0 / f"{res}_development.parquet"


def approved_fx(res):
    source = PROJECT / "data/regression/burak_17_1/source" / f"external_{res}.parquet"
    allow = read(PROJECT / "configs/external_fx/feature_allowlist.json")[f"{res}-maximum"]
    comparison = CONFIG.parent / "fx_validation_evidence.csv"
    require(sha(source) == allow["parquet_sha256"] and sha(comparison) == allow["tcmb_comparison_sha256"],
            "E-FX kaynak hash eşleşmesi yok")
    cols = tuple(allow["external_features"])
    require(cols and all(c.startswith(("usd_", "eur_")) for c in cols), "E-FX USD/EUR izin listesi")
    table = pd.read_parquet(source, columns=["reference_date", "fx_observation_date", "fx_available_date", *cols])
    for field in ("reference_date","fx_available_date","fx_observation_date"):
        table[field] = pd.to_datetime(table[field], format="ISO8601")
    table = table.set_index("reference_date", verify_integrity=True)
    require((table.fx_available_date <= table.index).all() and
            (table.fx_available_date - table.fx_observation_date).dt.days.eq(1).all(), "Kur erişimi ihlali")
    for c in ("usd", "eur"):
        require(table[f"{c}_try"].gt(0).all() and
                table[f"{c}_data_age_days"].eq((table.index - table.fx_observation_date).dt.days).all(), "Kur yaşı")
    require(not np.isinf(table[list(cols)].to_numpy()).any(), "Sonsuz kur girdisi")
    return cols, table[list(cols)], sha(source)


def probability(frame):
    p = frame[["prob_0", "prob_1", "prob_2"]].to_numpy(dtype=np.float64)
    require(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-6, rtol=0),
            "Geçersiz olasılık")
    require(np.array_equal(p.argmax(1), frame.prediction), "Sınıf sırası veya kayıtlı tahmin uyuşmazlığı")
    return p


def aligned(left, right, res):
    keys = ["series_id", "reference_date", *([] if res == "daily" else ["horizon"])]
    columns = keys + ["target_start_date", "target_end_date", "label", "dummy"]
    require(not left.duplicated(keys).any() and not right.duplicated(keys).any(), "Tekrarlı değerlendirme anahtarı")
    pd.testing.assert_frame_equal(left[columns].reset_index(drop=True), right[columns].reset_index(drop=True), check_dtype=False)
    require(set(left.label) == {0, 1, 2}, "Sınıf kapsamı")
    return left


def score_confusion(matrix):
    actual = matrix.sum(1)
    predicted = matrix.sum(0)
    correct = np.diag(matrix)
    precision = np.divide(correct, predicted, out=np.zeros(3), where=predicted != 0)
    recall = np.divide(correct, actual, out=np.zeros(3), where=actual != 0)
    f1 = np.divide(2 * correct, actual + predicted, out=np.zeros(3), where=(actual + predicted) != 0)
    return {"n": int(actual.sum()), "accuracy": float(correct.sum() / actual.sum()),
            "macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()),
            "macro_recall": float(recall.mean()), "macro_precision": float(precision.mean()),
            "weighted_f1": float(np.dot(f1, actual) / actual.sum()), "confusion": matrix.tolist(),
            "classes": {str(i): {"precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(actual[i])} for i in range(3)}}


class Scoring:
    def __init__(self, frame, resolution):
        self.y = frame.label.to_numpy(dtype=np.int8)
        self.bins = self.y * 3
        self.horizon = resolution != "daily"
        self.h = frame.horizon.to_numpy(dtype=np.int16) - 1 if self.horizon else np.zeros(len(frame), dtype=np.int16)
        self.k = {"daily": 1, "weekly": 4, "monthly": 6}[resolution]
        require(set(np.unique(self.h)) == set(range(self.k)), "Horizon kapsamı")
        self.offset = self.h * 9 + self.bins

    def cube(self, predicted):
        return np.bincount(self.offset + predicted, minlength=9 * self.k).reshape(-1, 3, 3)

    def fast(self, predicted):
        counts = self.cube(predicted)
        good = np.diagonal(counts, axis1=1, axis2=2)
        support = counts.sum(1) + counts.sum(2)
        return float(np.divide(2 * good, support, out=np.zeros_like(good, dtype=float), where=support > 0).mean())

    def all(self, predicted):
        counts = self.cube(predicted)
        return dict(score_confusion(counts.sum(0)), primary_f1=self.fast(predicted), coverage=1.0,
                    horizons={str(i + 1): score_confusion(m) for i, m in enumerate(counts)} if self.horizon else {})


def decision(p, weights):
    return (p * np.array(weights)).argmax(axis=1)


def decision_grid(pairs, c, progress=lambda: None):
    g = c["decision_grid"]
    grids = list(product(range(g["start_tenths"], g["end_tenths"] + 1), repeat=2))
    weights = [(a / 10, 1., b / 10) for a, b in grids]
    rows = []
    for i, w in enumerate(weights):
        rows.append([s.fast(decision(p, w)) for s, p in pairs])
        if i % 8 == 0:
            progress()
    def best(n):
        return max(range(len(rows)), key=lambda i: (round(float(np.mean(rows[i][:n])), 12),
                   -abs(weights[i][0] - 1) - abs(weights[i][2] - 1)))
    best_all = best(len(pairs))
    walk = [{"trained_on_folds": i, "next_fold": i + 1, "weights": weights[best(i)],
             "primary_f1": rows[best(i)][i], "default_f1": rows[weights.index((1.0, 1.0, 1.0))][i]}
            for i in range(1, len(pairs))]
    return weights[best_all], walk, [{"weights": w, "fold_scores": r} for w, r in zip(weights, rows)]


def class_weights(y, mode):
    if mode == "none":
        return None
    counts = np.bincount(np.asarray(y, dtype=np.int8), minlength=3)
    require(len(counts) == 3 and (counts > 0).all(), "Eğitim dağılımında üç sınıf zorunlu")
    weights = np.asarray(len(y) / (3 * counts), dtype=float)
    return (np.sqrt(weights) if mode == "soft" else weights).tolist()


def canonical_prediction(frame, task, stage):
    base_algo = config()["model_pairs"][task][0]
    previous = pd.read_parquet(paths(task, base_algo, stage) / "predictions.parquet")
    probability(previous)
    return aligned(previous, frame, task)


def load_stage(res, algo, fold):
    d = paths(res, algo, fold)
    info = read(d / "fit_result.json")
    p = d / "predictions.parquet"
    require(sha(p) == info["file_hashes"][p.name], f"E0 tahmin hash {res}/{algo}/{fold}")
    frame = pd.read_parquet(p)
    probability(frame)
    require(set(frame.label) == {0, 1, 2} and len(frame) == info["metrics"]["n"] == len(frame.drop_duplicates(
        ["series_id", "reference_date", *([] if res == "daily" else ["horizon"])])), "E0 anahtar ve etiket bütünlüğü")
    return frame, info


def small_checks(config_data, scratch):
    audit = read(E0 / "audit.json")
    integration = read(E0 / "integration.json")
    report0 = read(PROJECT / "reports/classification_e0/summary.json")
    require(report0["complete"] and report0["cv_fits"] == 36, "E0 tamamlanmamış")
    common = PROJECT / "configs/model_hyperparameters.json"
    guarded = [common, E0 / "integration.json", E0 / "audit.json",
               PROJECT / "reports/classification_e0/summary.json", PROJECT / "configs/project_scope.json",
               PROJECT / "regression/models/final_regression/manifest.json"]
    hardware = read(E0 / "hardware.json")
    checks = {"hardware": hardware, "live_memory_bytes": psutil.virtual_memory().total,
              "features": {}, "fx_source": {}, "e0_artifacts": 0}
    for res, pair in config_data["model_pairs"].items():
        require(integration[res]["status"] == "verified" and audit["tasks"][res]["status"] == "verified"
                and sha(data_file(res)) == integration[res]["sha256"], f"E0 data {res}")
        schema = schema_for(res)
        keys = [*schema.primary_key, schema.start, schema.end, schema.available, "label", *FOLDS, MAIN]
        data = pd.read_parquet(data_file(res), columns=keys)
        validate_windows(data, schema)
        require(not data.duplicated(list(schema.primary_key)).any(), f"E0 data repeated {res}")
        guarded.extend([data_file(res), E0 / "run" / f"{res}_reference_decision.json"])
        checks["features"][res] = len(schema.features)
        for stage in (*FOLDS, MAIN):
            pair_frames = [load_stage(res, algo, stage) for algo in pair]
            for (f, fit), algo in zip(pair_frames, pair):
                require(fit["fit_signature"]["features"] == list(schema.features) and
                        fit["fit_signature"]["profile_sha256"] == sha(common), "E0 model girdi/profil hash uyuşmazlığı")
                require(fit["fit_signature"]["data_sha256"] == integration[res]["sha256"] and
                        f.target_end_date.lt(fit["fit_signature"]["fold"]["selection_cutoff"]).all(), "E0 veri kesimi")
                guards = paths(res, algo, stage)
                guarded.extend([guards / "fit_result.json", guards / "predictions.parquet"])
                checks["e0_artifacts"] += 1
            f0, f1 = [f for f, _ in pair_frames]
            aligned(f0, f1, res)
            eligible = data.loc[data[stage].eq(2)]
            cols = [*schema.primary_key, schema.start, schema.end, "label"]
            pd.testing.assert_frame_equal(eligible[cols].reset_index(drop=True), f0[cols].reset_index(drop=True), check_dtype=False)
        for algo in pair:
            d = paths(res, algo, MAIN)
            fit = read(d / "fit_result.json")
            for n in ("class_mapping.json", "model.joblib", "preprocessing.joblib", "reload_inputs.parquet",
                      "reload_probabilities.npy", "feature_schema.json"):
                require(sha(d / n) == fit["file_hashes"][n], f"E0 model paketi {d}")
                guarded.append(d / n)
            mapping = read(d / "class_mapping.json")
            require([mapping[str(i)] for i in range(3)] == ["Düşüş", "Yatay", "Artış"] and
                    mapping["inclusive_flat_threshold_percent"] == (5 if res == "monthly" else 3), "Sınıf şeması")
            model, preprocess = (joblib.load(d / n) for n in ("model.joblib", "preprocessing.joblib"))
            x = pd.read_parquet(d / "reload_inputs.parquet").iloc[:8]
            got = model.predict_proba(preprocess.transform(x))
            require(np.array_equal(model.classes_, [0, 1, 2]), "Model sınıf yönleri")
            np.testing.assert_allclose(got, np.load(d / "reload_probabilities.npy")[:8], atol=1e-6, rtol=1e-5)
        if config_data["optional_fx"]:
            try:
                cols, _, digest = approved_fx(res)
                checks["fx_source"][res] = {"columns": list(cols), "sha256": digest}
            except Exception as exc:
                checks["fx_source"][res] = {"unavailable": str(exc)}
    p = np.array([[.4, .45, .15], [.1, .6, .3]])
    require(decision(p, (2, 1, 1)).tolist() == [0, 1], "Karar teknik testi")
    np.testing.assert_allclose(class_weights([0, 0, 1, 2], "balanced"), [2/3, 4/3, 4/3])
    dump(scratch / "state.json", {"test": True})
    require(read(scratch / "state.json")["test"], "Atomik checkpoint teknik testi")
    return checks, {str(p): sha(p) for p in dict.fromkeys(guarded)}


def fit_signature(spec, stage):
    res = spec["resolution"]
    integration = read(E0 / "integration.json")[res]
    extra, _, fx_sha = approved_fx(res) if spec["fx"] else ((), None, None)
    schema = schema_for(res, extra)
    dates = read(E0 / "audit.json")["tasks"][res]["folds"][stage]
    return {"spec": spec, "stage": stage, "data_sha256": integration["sha256"], "fx_sha256": fx_sha,
            "config_sha256": sha(CONFIG), "profile_sha256": sha(PROJECT / "configs/model_hyperparameters.json"),
            "schema_sha256": token(asdict(schema)), "dates": dates, "feature_schema": asdict(schema)}


def worker(request):
    req = read(Path(request))
    directory = Path(request).parent
    signature = req["signature"]
    # JSON serializes tuples as lists.
    require(token(fit_signature(signature["spec"], signature["stage"])) == token(signature), "Fit girdisi değişti")
    spec = signature["spec"]
    res, algo, stage = spec["resolution"], spec["algorithm"], signature["stage"]
    source = data_file(res)
    require(sha(source) == signature["data_sha256"], "Geliştirme dosyası hash")
    extra, fx, _ = approved_fx(res) if spec["fx"] else ((), None, None)
    schema = schema_for(res, extra)
    f = pd.read_parquet(source, columns=list(dict.fromkeys([*schema.required, stage] if not extra else
                        [*[c for c in schema.required if c not in extra], stage])))
    if extra:
        f = f.join(fx, on="reference_date", validate="many_to_one")
        require(f.reference_date.isin(fx.index).all(), "Kur kapsamı eksik")
    tr, val = f.loc[f[stage].eq(1)], f.loc[f[stage].eq(2)]
    dates = signature["dates"]
    require(len(tr) == dates["train_rows"] and len(val) == dates["validation_rows"]
            and tr[schema.available].le(dates["fit_cutoff"]).all()
            and val[schema.available].le(dates["selection_cutoff"]).all(), "Fold kesimi veya satır sayısı")
    del f
    validate_windows(tr, schema)
    validate_windows(val, schema)
    started = time.monotonic()
    calls = directory / "calls.jsonl"
    policy = profiles()["early_stopping"]

    def record(kind, **attrs):
        with calls.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"kind": kind, "at": at(), **attrs}) + "\n")

    def train(device=None):
        cfg = settings("classification", algo, device=device)
        supplied = cfg["model_params"] | spec["params"]
        kwargs = dict(random_state=cfg["random_state"], n_jobs=cfg["n_jobs"],
                      categorical=schema.categorical, device=cfg["device"])
        weights = class_weights(tr.label, spec["class_weight"])

        def model(parameters, class_values):
            model_kwargs = parameters.copy()
            if class_values is not None:
                field = "class_weight" if algo == "logistic" else "class_weights"
                model_kwargs[field] = dict(enumerate(class_values)) if algo == "logistic" else class_values
            return create_model("classification", algo, model_kwargs, **kwargs)

        def preprocessing():
            return build_preprocessing_pipeline("classification", algo, schema, cfg["preprocessing"])

        early = {"status": "not_applicable"}
        if algo in ITERATIONS:
            inner = inner_split(tr, schema, "full" if res != "monthly" else "horizon", dates["fit_cutoff"], policy["calendar_fraction"])
            fallback = min(supplied[ITERATIONS[algo]], policy["fallback_iterations"])
            def inner_model():
                fit_weights = class_weights(inner.train.label, spec["class_weight"])
                estimator = model(supplied, fit_weights)
                record("inner_fit", device=cfg["device"], class_weights=fit_weights)
                return estimator
            chosen, early = choose_iterations(algo, inner, schema, preprocessing(), inner_model, policy["patience"], fallback)
            supplied[ITERATIONS[algo]] = chosen
        y = tr.label.to_numpy()
        pre = preprocessing()
        x = pre.fit_transform(select_features(tr, schema), y)
        estimator = model(supplied, weights)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            require(sum(x["kind"] == "outer_fit" for x in Orchestrator.calls(directory)) < req["outer_limit"], "Mutlak temel fit sınırı")
            record("outer_fit", device=cfg["device"], class_weights=weights)
            estimator.fit(x, y)
        del x
        return pre, estimator, supplied, weights, early, [str(w.message) for w in caught], cfg["device"]

    fallback = None
    try:
        fitted = train()
    except Exception as exc:
        profile = settings("classification", algo)
        if profile["device"] != "cuda:0" or not any(s in str(exc).lower() for s in ("cuda", "gpu", "out of memory")):
            raise
        fallback = str(exc)[:1500]
        record("gpu_fallback", reason=fallback)
    if fallback:
        fitted = train("cpu")
    pre, model, params, weights, early, messages, device = fitted
    p = np.asarray(model.predict_proba(pre.transform(select_features(val, schema))))
    require(np.array_equal(model.classes_, [0, 1, 2]), "Yeni model olasılık sütunu")
    pred = val[[*schema.primary_key, "category", schema.start, schema.end, "label"]].copy()
    pred["dummy"] = int(np.bincount(tr.label, minlength=3).argmax())
    pred[["prob_0", "prob_1", "prob_2"]] = p
    pred["prediction"] = p.argmax(1).astype("int8")
    probability(pred)
    canonical_prediction(pred, res, stage)
    pp = directory / "predictions.parquet"
    pred.to_parquet(pp, index=False, compression="zstd")
    files = {pp.name: sha(pp)}
    if stage == MAIN:
        file = directory / "pipeline.joblib"
        joblib.dump({"model": model, "preprocessing": pre}, file, compress=3)
        sample = select_features(val, schema).iloc[:16]
        loaded = joblib.load(file)
        np.testing.assert_allclose(loaded["model"].predict_proba(loaded["preprocessing"].transform(sample)),
                                   p[:len(sample)], atol=1e-6, rtol=1e-5)
        files[file.name] = sha(file)
    dump(directory / "result.json", {"status": "success", "experiment_id": req["experiment_id"],
         "signature": signature, "files": files, "seconds": time.monotonic()-started, "device": device,
         "parameters": params, "class_weights": weights, "early_stopping": early, "warnings": messages,
         "n_iter": getattr(model, "n_iter_", np.array([])).tolist(), "fallback": fallback,
         "metrics": Scoring(pred, res).all(pred.prediction.to_numpy()), "libs": {p:version(p) for p in LIBS}})




def stage_results(res, frames, weights=(1, 1, 1)):
    return [Scoring(f, res).all(decision(probability(f), weights)) for f in frames]


def summarise(cv):
    x = [v["primary_f1"] for v in cv]
    return float(np.mean(x)), float(np.std(x))


def method(res, name, cv, main=None, **metadata):
    mean, sd = summarise(cv)
    return {"resolution": res, "name": name, "cv_scores": cv, "cv_mean": mean, "cv_std": sd,
            "validation": main, **metadata}


class Orchestrator:
    def __init__(self, c, identity):
        self.cfg = c
        self.checkpoint_path = RUN / "checkpoint.json"
        self.status_path = RUN / "status.json"
        self.identity = identity
        fingerprint = token({"config": sha(CONFIG), "code": sha(Path(__file__)),
                             "report": sha(HERE / "report_improvement_v2.py"),
                             "e0": sha(E0 / "integration.json"), "fx_evidence": sha(CONFIG.parent / "fx_validation_evidence.csv"),
                             "profile": sha(PROJECT / "configs/model_hyperparameters.json"),
                             "libraries": {p: version(p) for p in LIBS}})
        now = time.time()
        if self.checkpoint_path.exists():
            self.state = read(self.checkpoint_path)
            require(self.state["fingerprint"] == fingerprint, "Resume için veri, kod, ortam ve yapılandırma aynı olmalı")
            require(self.state.get("terminal") not in ("COMPLETED", "COMPLETED_WITH_SKIPS", "TIME_BUDGET_EXHAUSTED"),
                    "Bu çalıştırma tamamlandı veya zaman bütçesi tükendi")
            require(not same_process(self.state.get("worker")), "Önceki alt süreç hâlâ çalışıyor")
        else:
            self.state = {"run_id": "classification-v2-"+uuid.uuid4().hex[:12], "fingerprint": fingerprint,
                          "start_epoch": now, "deadline_epoch": now+c["budget_seconds"], "attempts": {},
                          "methods": {}, "skipped": {}, "stages": [], "worker": None, "protected": {},
                          "last_error": None, "terminal": None, "admitted_validation": []}
        self.start_mono = time.monotonic() - max(0., now-self.state["start_epoch"])
        self.deadline = time.monotonic() + min(c["budget_seconds"], self.state["deadline_epoch"]-now)
        self.last_heartbeat = 0
        self.current = {}
        self.status = "INITIALIZING"
        self.timed_out = False
        self.phase = "Başlangıç kontrolleri"
        self.save()
        self.beat(force=True)

    def remaining(self):
        return max(0., min(self.deadline-time.monotonic(), self.state["deadline_epoch"]-time.time()))

    def work_remaining(self):
        return max(0., self.remaining()-self.cfg["report_reserve_seconds"])

    def save(self):
        dump(self.checkpoint_path, self.state)

    def event(self, label, **contents):
        print(json.dumps({"at": at(), "event": label, **contents}, ensure_ascii=False), flush=True)

    def beat(self, force=False):
        now = time.monotonic()
        if not force and now-self.last_heartbeat < self.cfg["heartbeat_seconds"]:
            return
        self.last_heartbeat = now
        attempts = [row for entries in self.state["attempts"].values() for row in entries]
        best = {}
        for m in self.state["methods"].values():
            v = m["validation"]
            if v:
                r = m["resolution"]
                if r not in best or v["primary_f1"] > best[r]["validation_primary_f1"]:
                    best[r] = {"experiment": m["name"], "cv_primary_f1": m["cv_mean"],
                               "validation_primary_f1": v["primary_f1"]}
        row = {"run_id": self.state["run_id"], "pid": self.identity["pid"],
               "process_creation_time": self.identity["creation_time"], "start_time": at(self.state["start_epoch"]),
               "last_heartbeat": at(), "elapsed_seconds": round(now-self.start_mono, 1),
               "remaining_seconds": round(self.remaining(), 1), "status": self.status, "stage": self.phase,
               "completed_stages": self.state["stages"], "task": None, "algorithm": None, "fold": None,
               **self.current, "completed_base_fits": sum(a["status"] == "success" for a in attempts),
               "attempted_base_fits": len(attempts), "internal_fits": sum(a.get("inner_calls", 0) for a in attempts),
               "failed_fits": sum(a["status"] in ("failed", "timed_out", "interrupted") for a in attempts),
               "skipped": self.state["skipped"], "best_development": best, "last_error": self.state["last_error"],
               "worker": self.state["worker"], "log": str(RUN / "run.log"), "report": str(REPORT),
               "report_exists": REPORT.is_file()}
        artifact = self.current.get("attempt_directory")
        if artifact:
            p = Path(artifact)/"calls.jsonl"
            if p.exists():
                row["internal_fits"] += sum(x.get("kind") == "inner_fit" for x in self.calls(Path(artifact)))
        dump(self.status_path, row)

    def skip(self, name, reason):
        if self.state["skipped"].get(name) != reason:
            self.state["skipped"][name] = reason
            self.event("skip", experiment=name, reason=reason)
            self.save()

    def stage(self, name):
        self.phase = name
        self.current = {}
        self.event("stage", name=name, seconds_remaining=round(self.remaining(), 1))
        self.beat(force=True)

    def finish_stage(self, name):
        if name not in self.state["stages"]:
            self.state["stages"].append(name)
        self.save()
        self.beat(force=True)

    def remember(self, m):
        self.state["methods"][f'{m["resolution"]}/{m["name"]}'] = m
        self.event("development_result", resolution=m["resolution"], experiment=m["name"],
                   cv=m["cv_mean"], validation=m["validation"]["primary_f1"] if m["validation"] else None)
        self.save()
        self.beat(force=True)
        return m

    def allow_work(self):
        self.beat()
        if self.work_remaining() <= 0:
            self.timed_out = True
            raise TimeoutError("Eğitim bütçesi sona erdi, rapor rezervine geçiliyor.")

    @staticmethod
    def calls(directory):
        p = directory / "calls.jsonl"
        if not p.exists():
            return []
        values = []
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                values.append(json.loads(line))
            except ValueError:
                continue
        return values

    def validate_result(self, directory, signature, identity):
        try:
            r = read(directory/"result.json")
            require(r["status"] == "success" and r["experiment_id"] == identity and
                    token(r["signature"]) == token(signature), "Checkpoint imzası")
            require(all(sha(directory/n) == digest for n, digest in r["files"].items()), "Checkpoint dosya hash")
            return r
        except (ValueError, FileNotFoundError, KeyError):
            return None

    def estimate(self, spec, stage):
        res, algo = spec["resolution"], spec["algorithm"]
        ref = read(paths(res, algo, stage)/"fit_result.json")
        estimate = ref["seconds"]
        if algo == "logistic":
            old = max(ref["iterations_observed"] or [500])
            estimate *= max(1, spec["params"].get("max_iter", 500)/max(1, old))
        matching = [entry for rows in self.state["attempts"].values() for entry in rows
                    if entry["status"] == "success" and entry["spec"] == spec and entry["stage"] == stage]
        if matching:
            estimate = max(estimate, matching[-1]["seconds"])
        return math.ceil(22+1.45*estimate)

    def fit(self, spec, stage):
        sig = fit_signature(spec, stage)
        fit_id = f'{spec["resolution"]}-{spec["name"]}-{stage}-{token(sig)[:12]}'
        attempts = self.state["attempts"].setdefault(fit_id, [])
        for row in attempts:
            result = self.validate_result(Path(row["directory"]), sig, fit_id)
            if result:
                row.update(status="success", seconds=result["seconds"],
                           inner_calls=sum(x["kind"] == "inner_fit" for x in self.calls(Path(row["directory"]))))
                self.save()
                return row
            if row["status"] == "running":
                row["status"] = "interrupted"
                row["inner_calls"] = sum(x["kind"] == "inner_fit" for x in self.calls(Path(row["directory"])))
            if row["status"] == "success":
                raise ValueError(f"Tamamlanan kontrol noktası artık doğrulanamıyor: {fit_id}")
        if len(attempts) >= 2 or any(x["status"] == "failed" for x in attempts):
            self.skip(fit_id, "Önceki başarısız deneme kaydedildi")
            return None
        estimate = self.estimate(spec, stage)
        if self.work_remaining() < estimate:
            self.skip(fit_id, f"Kalan eğitim rezervi {self.work_remaining():.0f} sn, fit tahmini {estimate} sn")
            if self.work_remaining() <= 0:
                self.timed_out = True
            return None
        prior = [x for attempts_by_id in self.state["attempts"].values() for x in attempts_by_id]
        outer_used = sum(sum(e["kind"] == "outer_fit" for e in self.calls(Path(x["directory"]))) for x in prior)
        if max(len(prior),outer_used) >= self.cfg["max_base_fits"]:
            self.skip(fit_id, "Fit bütçesi")
            return None
        directory = RUN/"fits"/fit_id/f"attempt-{len(attempts)+1}"
        directory.mkdir(parents=True, exist_ok=False)
        request = directory/"request.json"
        dump(request, {"signature": sig, "experiment_id": fit_id, "outer_limit": self.cfg["max_base_fits"]-outer_used})
        row = {"status": "running", "directory": str(directory), "spec": spec, "stage": stage,
               "fit_id": fit_id, "started": at(), "estimated_seconds": estimate}
        attempts.append(row)
        self.current = {"task": spec["resolution"], "algorithm": spec["algorithm"], "fold": stage,
                        "experiment": spec["name"], "attempt_directory": str(directory)}
        self.save()
        self.beat(force=True)
        self.event("fit_started", experiment_id=fit_id, estimate=estimate, spec=spec)
        t = time.monotonic()
        with (directory/"fit.log").open("ab") as log:
            with subprocess.Popen([str(PROJECT/".venv/Scripts/python.exe"), "-B", "-u", str(Path(__file__)),
                                   "--worker", str(request)], cwd=PROJECT, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW) as proc:
                self.state["worker"] = process_identity(proc.pid)
                self.save()
                try:
                    while proc.poll() is None:
                        if self.work_remaining() <= 0:
                            proc.kill()
                            proc.wait(timeout=20)
                            self.timed_out = True
                            row["status"] = "timed_out"
                            break
                        self.beat()
                        time.sleep(min(.8, self.work_remaining()))
                except BaseException:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=20)
                    raise
                code = proc.returncode
        self.state["worker"] = None
        original = row["status"]
        r = self.validate_result(directory, sig, fit_id) if code == 0 and original != "timed_out" else None
        row.update(seconds=time.monotonic()-t, return_code=code,
                   inner_calls=sum(x["kind"] == "inner_fit" for x in self.calls(directory)),
                   outer_calls=sum(x["kind"] == "outer_fit" for x in self.calls(directory)))
        if r:
            row.update(status="success", seconds=r["seconds"])
            self.event("fit_completed", experiment_id=fit_id, seconds=row["seconds"], primary_f1=r["metrics"]["primary_f1"],
                       warnings=r["warnings"])
        else:
            if original != "timed_out":
                row["status"] = "failed"
            self.state["last_error"] = f'{fit_id} — {row["status"]}, çıkış {code}. Ayrıntı {directory/"fit.log"}'
            self.event("fit_error", issue=self.state["last_error"])
        self.current = {}
        self.save()
        self.beat(force=True)
        return row if r else None

    def previous_models(self):
        self.stage("A ve B — Karar ağırlıkları ve ensemble")
        for res, (algo, other) in self.cfg["model_pairs"].items():
            self.allow_work()
            if all(f"{res}/{name}" in self.state["methods"] for name in ("E0","E0-finalist","E0-karar","ensemble","Dummy")):
                continue
            base = [load_stage(res, algo, f)[0] for f in FOLDS]
            alternate = [load_stage(res, other, f)[0] for f in FOLDS]
            a = [(Scoring(aligned(f, g, res), res), probability(f), probability(g)) for f, g in zip(base, alternate)]
            base_paths = [str(paths(res, algo, MAIN))]
            alt_paths = [str(paths(res, other, MAIN))]
            models = [{"name":"E0","algorithm":algo,"cv":[s.all(p.argmax(1)) for s,p,_ in a], "weights":(1,1,1),
                       "packages":base_paths},
                      {"name":"E0-finalist","algorithm":other,"cv":[s.all(q.argmax(1)) for s,_,q in a], "weights":(1,1,1),
                       "packages":alt_paths}]
            w, walk, grid = decision_grid([(s,p) for s,p,_ in a], self.cfg, self.allow_work)
            models.append({"name":"E0-karar","algorithm":algo,"cv":[s.all(decision(p,w)) for s,p,_ in a],
                           "weights":w,"packages":base_paths,"walk_forward":walk})
            combinations = []
            for alpha in self.cfg["ensemble_alphas"]:
                m = [s.all((alpha*p+(1-alpha)*q).argmax(1)) for s,p,q in a]
                combinations.append((alpha,m))
            alpha, cv = max(combinations,key=lambda row: (summarise(row[1])[0], -abs(row[0]-.5)))
            best_single = max(summarise(x["cv"])[0] for x in models)
            enough = summarise(cv)[0] >= best_single+self.cfg["gain_min"]-SCORE_EPS
            models.append({"name":"ensemble","algorithm":f"{algo}+{other}","cv":cv,"weights":(1,1,1),
                           "alpha":alpha,"packages":base_paths+alt_paths,"retain":enough})
            if not enough:
                self.skip(f"{res}/ensemble-adaylığı","En iyi tekil CV tarifine göre 0,005 kazanım yok")
            recipe_path = RUN/"decisions"/f"{res}-e0.json"
            dump(recipe_path, {"decision_grid":grid, "walk_forward":walk, "weights":w,
                 "ensemble_grid":[{"alpha":a,"fold_scores":[m["primary_f1"] for m in metrics]} for a,metrics in combinations],
                 "alpha":alpha, "frozen_choices":models})
            main, mfit = load_stage(res, algo, MAIN)
            oth, _ = load_stage(res, other, MAIN)
            scorer = Scoring(aligned(main, oth, res), res)
            p,q = probability(main),probability(oth)
            for m in models:
                prediction = (m["alpha"]*p+(1-m["alpha"])*q).argmax(1) if "alpha" in m else (
                    q.argmax(1) if m["name"] == "E0-finalist" else decision(p,m["weights"]))
                self.remember(method(res,m["name"],m["cv"],scorer.all(prediction),algorithm=m["algorithm"],
                    weights=m["weights"],alpha=m.get("alpha"),packages=m["packages"],
                    freeze=str(recipe_path),freeze_sha256=sha(recipe_path),retain=m.get("retain",True),
                    walk_forward=m.get("walk_forward",[]),feature_allowlist=features(res),
                    convergence=mfit["iterations_observed"] if algo=="logistic" and m["name"]=="E0" else None))
            self.remember(method(res,"Dummy",[Scoring(f,res).all(f.dummy) for f in base],scorer.all(main.dummy),
                                 algorithm="çoğunluk",weights=(1,1,1),retain=False,packages=[]))
        self.finish_stage("A ve B")
        self.skip("Ek yön baseline","Bu çalışma mevcut ortak Dummy kapsamını korudu. Ek fiyat yönü referansı için ayrı doğrulanmış geçmiş yön serisi kurulmadı.")

    def run_cv(self,spec, tune_decision=False):
        res, name = spec["resolution"],spec["name"]
        self.allow_work()
        existing = self.state["methods"].get(f"{res}/{name}")
        if existing:
            return existing
        full_estimate = sum(self.estimate(spec,f) for f in FOLDS)
        if self.work_remaining() < full_estimate:
            self.skip(f"{res}/{name}",f"Üç fold için {full_estimate} sn tahmin, {self.work_remaining():.0f} sn kullanılabilir")
            return None
        fits = []
        for fold in FOLDS:
            fit = self.fit(spec,fold)
            if fit is None:
                return None
            fits.append(fit)
        frames = [pd.read_parquet(Path(f["directory"])/"predictions.parquet") for f in fits]
        records = [read(Path(f["directory"])/"result.json") for f in fits]
        freeze = RUN/"decisions"/f"{res}-{name}.json"
        w, walk, grid = (decision_grid([(Scoring(f,res),probability(f)) for f in frames],self.cfg,self.allow_work)
                         if tune_decision else ((1,1,1),[],[]))
        dump(freeze,{"spec":spec,"raw_weights":[1,1,1],"optimized_weights":w,"grid":grid,"walk_forward":walk,
                     "cv_hashes":[r["files"]["predictions.parquet"] for r in records]})
        common = dict(algorithm=spec["algorithm"],spec=spec,freeze=str(freeze),freeze_sha256=sha(freeze),
                      packages=[],retain=True,feature_allowlist=list(records[0]["signature"]["feature_schema"]["feature_order"]),
                      iterations=[r["n_iter"] for r in records],warnings=[r["warnings"] for r in records],
                      total_fit_seconds=sum(r["seconds"] for r in records))
        if tune_decision:
            self.remember(method(res,name+"-karar",stage_results(res,frames,w),weights=w,walk_forward=walk,**common))
        return self.remember(method(res,name,stage_results(res,frames),weights=(1,1,1),**common))

    def best_spec(self, res):
        values = [m for m in self.state["methods"].values() if m["resolution"]==res and m.get("spec") and not m["spec"]["fx"]]
        old = self.state["methods"][f"{res}/E0"]
        if values:
            pick = max(values,key=lambda m:m["cv_mean"])
            if pick["cv_mean"] >= old["cv_mean"]+self.cfg["gain_min"]:
                return pick["spec"]
        return candidate(res,"temel",params=({"max_iter":self.cfg["logistic_max_iter"]} if res=="monthly" and
                         self.state["methods"].get("monthly/yakinsama") and
                         not any(self.state["methods"]["monthly/yakinsama"]["warnings"]) else {}))

    def train(self, preflight):
        self.stage("C — Aylık Logistic Regression yakınsaması")
        monthly = {"max_iter":self.cfg["logistic_max_iter"]}
        convergence = self.run_cv(candidate("monthly","yakinsama",params=monthly))
        self.finish_stage("C")
        self.stage("D — Sınıf ağırlığı")
        balanced = {}
        for res in self.cfg["task_order"]:
            balanced[res] = self.run_cv(candidate(res,"class-weight",class_weight="balanced",
                                      params=monthly if res=="monthly" and convergence else {}),True)
        self.finish_stage("D")
        self.stage("E — Bütçeli opsiyonel iyileştirmeler")
        if self.cfg["optional_soft"]:
            soft = []
            for res, m in balanced.items():
                if not m:
                    continue
                old = self.state["methods"][f"{res}/E0"]
                delta = m["cv_mean"]-old["cv_mean"]
                loss = np.mean([a["accuracy"]-b["accuracy"] for a,b in zip(old["cv_scores"],m["cv_scores"])])
                recall_gain = np.mean([b["classes"]["0"]["recall"]-a["classes"]["0"]["recall"]
                                      for a,b in zip(old["cv_scores"],m["cv_scores"])])
                if recall_gain > .02 and (delta < 0 or loss > self.cfg["accuracy_alert"]):
                    soft.append((recall_gain,res,m))
            if soft:
                _,res,m=max(soft,key=lambda r:r[0])
                self.run_cv(m["spec"]|{"name":"soft-weight","class_weight":"soft"},True)
            else:
                self.skip("Yumuşak sınıf ağırlığı","CV belirgin düşüş Recall kazanımıyla birlikte Macro F1/Accuracy kaybı göstermedi")
        if self.cfg["optional_tuning"] and all(balanced.values()):
            targets = []
            for res in ("weekly","daily"):
                old = self.state["methods"][f"{res}/E0"]
                strongest = max(m["cv_mean"] for m in self.state["methods"].values()
                                if m["resolution"]==res and m.get("retain"))
                decline = float(np.mean([m["classes"]["0"]["recall"] for m in old["cv_scores"]]))
                if strongest-old["cv_mean"]<self.cfg["strong_gain"] and decline<.6:
                    targets.append((decline,res))
            if not targets:
                self.skip("Küçük hiperparametre taraması","Ağaç görevlerinde güçlü CV kazanımı var veya düşüş Recall ek taramayı desteklemiyor")
            for _,res in sorted(targets)[:self.cfg["optional_tuning_max_tasks"]]:
                base=self.best_spec(res)
                existing=settings("classification",base["algorithm"])["model_params"]|base["params"]
                trials = ({"depth":max(3,existing["depth"]-1)},{"learning_rate":existing["learning_rate"]*.8},
                          {"l2_leaf_reg":existing["l2_leaf_reg"]+2})
                for i, param in enumerate(trials[:self.cfg["optional_tuning_max_trials_per_task"]],1):
                    self.run_cv(base|{"name":f"tuning-{i}","params":base["params"]|param})
        else:
            self.skip("Küçük hiperparametre taraması","Temel dengeli CV aşaması eksik veya ayar kapalı")
        self.finish_stage("E")
        self.stage("F — Opsiyonel E-FX")
        approved = [res for res in ("monthly","weekly","daily") if "columns" in preflight["fx_source"].get(res,{})]
        if self.cfg["optional_fx"] and all(balanced.values()) and approved and self.work_remaining()>360:
            res=approved[0]
            base=self.best_spec(res)
            self.run_cv(base|{"name":"E-FX","fx":True})
        else:
            self.skip("E-FX","Bütçe, tamamlanan temel CV veya doğrulanmış USD/EUR önkoşulu karşılanmadı")
        self.finish_stage("F")

    def validate_finalists(self):
        self.stage("Yeni adayların ana doğrulaması")
        if not self.state.get("validation_frozen"):
            ranked = []
            for m in self.state["methods"].values():
                if m.get("spec") and m["validation"] is None:
                    base=self.state["methods"][f'{m["resolution"]}/E0']
                    gain=m["cv_mean"]-base["cv_mean"]
                    if gain >= self.cfg["gain_min"]-SCORE_EPS:
                        ranked.append((gain,m))
            ranked.sort(key=lambda item:(-item[0],item[1]["cv_std"],item[1]["name"]))
            groups = []
            seen = set()
            for gain,m in ranked:
                spec = m["spec"]
                key = (spec["resolution"],spec["name"])
                if key not in seen and self.work_remaining() >= self.estimate(spec,MAIN):
                    groups.append({"spec":spec,"decision_recipe":m["name"],"cv_gain":gain})
                    seen.add(key)
                if len(groups)==self.cfg["max_new_validation_recipes"]:
                    break
            self.state["admitted_validation"]=groups
            self.state["validation_frozen"]=True
            frozen=RUN/"decisions/new_validation_freeze.json"
            dump(frozen,groups)
            self.state["validation_freeze_sha256"]=sha(frozen)
            self.save()
            self.event("validation_frozen", recipes=groups)
        require(sha(RUN/"decisions/new_validation_freeze.json")==self.state["validation_freeze_sha256"],"Dondurulan ana doğrulama planı")
        if not self.state["admitted_validation"]:
            self.skip("Yeni ana doğrulama fitleri","CV +0,005 koşulunu ve kalan süreyi birlikte sağlayan yeni fit tarifi yok")
        for item in self.state["admitted_validation"]:
            spec=item["spec"]
            row=self.fit(spec,MAIN)
            if not row:
                continue
            d=Path(row["directory"])
            frame=pd.read_parquet(d/"predictions.parquet")
            result=read(d/"result.json")
            for name in (spec["name"],spec["name"]+"-karar"):
                m=self.state["methods"].get(f'{spec["resolution"]}/{name}')
                if m:
                    require(sha(Path(m["freeze"]))==m["freeze_sha256"],"Ana doğrulama öncesi karar dondurması")
                    m.update(validation=stage_results(spec["resolution"],[frame],m["weights"])[0],
                             packages=[str(d/"pipeline.joblib")], validation_fit=result)
                    self.remember(m)
        self.finish_stage("Ana doğrulama")

    def finalize(self):
        from report_improvement_v2 import finish
        self.phase="Sonuç ve rapor"
        self.current={}
        self.beat(force=True)
        broken=[p for p,digest in self.state["protected"].items() if not Path(p).is_file() or sha(Path(p))!=digest]
        self.state["protected_changed"]=broken
        if broken:
            self.state["last_error"]="Korunan dosya eşleşmesi değişti"
        self.state["end_epoch"]=time.time()
        self.status=("FAILED" if broken or self.status=="FAILED" else "STOPPED" if self.status=="STOPPED" else
                     "TIME_BUDGET_EXHAUSTED" if self.timed_out or self.remaining()<=0 else
                     "COMPLETED_WITH_SKIPS" if self.state["skipped"] else "COMPLETED")
        self.state["terminal"]=self.status
        finish(self.state,self.cfg,RUN,REPORT)
        self.save()
        self.beat(force=True)
        self.event("finished",status=self.status,report=str(REPORT))


def run():
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/"run.lock").open("a+b") as lock:
        if lock.tell()==0:
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return
        with (RUN/"run.log").open("a",encoding="utf-8",buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            identity=process_identity(os.getpid())
            require(identity is not None and Path(identity["cwd"]).resolve()==PROJECT.resolve(), "İşlem çalışma dizini")
            orchestrator=Orchestrator(config(),identity)
            dump(RUN/"process.json",{**identity,"run_id":orchestrator.state["run_id"],"python":sys.executable,
                 "prefix":sys.prefix,"original_start_time":at(orchestrator.state["start_epoch"])})
            try:
                preflight_path=RUN/"preflight.json"
                if not preflight_path.exists():
                    with tempfile.TemporaryDirectory(dir=RUN) as name:
                        checks, guarded=small_checks(orchestrator.cfg,Path(name))
                    orchestrator.state["protected"]=guarded
                    orchestrator.save()
                    dump(preflight_path,checks)
                else:
                    checks=read(preflight_path)
                    require(orchestrator.state["protected"] and all(sha(Path(p))==d for p,d in
                            orchestrator.state["protected"].items()),"Resume koruma hash kontrolü")
                orchestrator.event("startup_checks_passed",checks=checks)
                orchestrator.status="RUNNING"
                orchestrator.finish_stage("Başlangıç kontrolleri")
                orchestrator.previous_models()
                orchestrator.train(checks)
                orchestrator.validate_finalists()
            except TimeoutError:
                orchestrator.timed_out=True
            except KeyboardInterrupt:
                orchestrator.status="STOPPED"
                orchestrator.state["last_error"]="Kullanıcı kesintisi"
            except Exception:
                orchestrator.status="FAILED"
                orchestrator.state["last_error"]=traceback.format_exc()[-3500:]
                traceback.print_exc()
            try:
                orchestrator.finalize()
            except Exception:
                orchestrator.status="FAILED"
                orchestrator.state["terminal"]="FAILED"
                orchestrator.state["last_error"]=traceback.format_exc()[-3500:]
                orchestrator.save()
                orchestrator.beat(force=True)
                traceback.print_exc()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run",action="store_true")
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--worker")
    args=cli.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.self_test:
        with tempfile.TemporaryDirectory(dir=HERE) as name:
            checks,_=small_checks(config(),Path(name))
        print(json.dumps(checks,ensure_ascii=False,indent=2))
    else:
        run()



