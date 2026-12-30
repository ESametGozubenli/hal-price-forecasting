"""Read archive metadata only; no old models are deserialized."""
import csv
import json
from pathlib import Path
from stage_a import ALGORITHMS, PROJECT, sha

def index():
    base = PROJECT / "reports/stage_07_09_regression"
    candidates = {}
    for name in ("fold_results.csv", "FOLD_METRICS_FINAL_E0.csv"):
        with (base / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["stage"] != "e0" or row["status"] not in {"COMPLETED", "SKIPPED"}:
                    continue
                key = ("regression", row["resolution"], row["target_type"], row["algorithm"], row["fold"])
                folder = PROJECT / "regression/results/burak_17_1" / row["experiment_id"]
                audits = list(folder.glob("attempt-*/metadata.json"))
                paths = sorted(audits, key=lambda item: item.stat().st_mtime_ns)
                artifact = paths[-1] if paths else None
                meta = json.loads(artifact.read_text(encoding="utf-8")) if artifact else {}
                evidence = {"source_hash": meta.get("source_sha256"), "feature_order_recorded": bool(meta.get("feature_order")),
                            "fold": meta.get("fold"), "metadata_sha256": sha(artifact) if artifact else None,
                            "metadata_keys": sorted(meta), "seed": meta.get("random_state"),
                            "versions": meta.get("versions"), "fit_cutoff": meta.get("fit_cutoff"),
                            "parameters": meta.get("parameters"), "observation_rule": meta.get("observation_rule"),
                            "target_transform": "direct (legacy E0 protocol)",
                            "predictions": str(artifact.parent / "predictions.csv") if artifact and (artifact.parent / "predictions.csv").is_file() else None}
                candidates[key] = {"legacy_status": row["status"], "artifact": str(artifact) if artifact else None,
                                   "evidence": evidence}
    for artifact in (PROJECT / "classification/e0_resul_v17/run/cv").glob("*/*/*/fit_result.json"):
        meta = json.loads(artifact.read_text(encoding="utf-8"))
        key = ("classification", meta["resolution"], "direction", meta["algorithm"], meta["stage"].replace("cv_", ""))
        candidates[key] = {"legacy_status": meta["status"], "artifact": str(artifact),
                           "evidence": {"fit_signature": meta.get("fit_signature"),
                                        "metadata_sha256": sha(artifact), "metadata_keys": sorted(meta),
                                        "artifact_hashes": meta.get("file_hashes"),
                                        "parameters": meta.get("effective_model_parameters"),
                                        "prediction_files": [str(path) for path in artifact.parent.glob("*pred*")]}}
    entries = []
    for task, names in ALGORITHMS.items():
        for resolution in ("daily", "weekly", "monthly"):
            for target in ("minimum", "maximum") if task == "regression" else ("direction",):
                for name in names:
                    for fold in ("fold_1", "fold_2", "fold_3"):
                        key = task, resolution, target, name, fold
                        candidate = candidates.get(key, {})
                        status = candidate.get("legacy_status", "").lower()
                        if status in {"completed", "success"}:
                            category = "VERIFY_AFTER_DELIVERY" if candidate["artifact"] else "INSUFFICIENT_RECORD"
                        elif status == "skipped":
                            category = "NEEDS_FIT_IF_NOT_REUSED"
                        else:
                            category = "NEEDS_FIT_IF_NOT_REUSED"
                        entries.append(dict(zip(("task", "resolution", "target", "algorithm", "fold"), key)) |
                                       candidate | {"category": category})
    return entries

if __name__ == "__main__":
    from collections import Counter
    import sys
    entries = index()
    Path(sys.argv[1]).write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(dict(Counter(item["category"] for item in entries)))
    print(dict(Counter(item["algorithm"] + "/" + item.get("legacy_status", "none")
                       for item in entries if item.get("legacy_status"))))
