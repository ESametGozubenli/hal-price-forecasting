"""Independent read-only validation of the three academic deliveries."""
import hashlib
import json
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np

from stage_a import PROJECT, sha
from operations import atomic_json

HOME = Path(__file__).resolve().parent
INPUT = PROJECT / "academic_revision/input_data"
BASE = PROJECT / "data/regression/burak_17_1/source"
WORK = HOME / "stage_b"
SOURCE_NAMES = ("Veri_17_1.zip", "HAL_Akademik_17_1_r1_Ek.zip", "HAL_Akademik_17_1_r2_Ek_Teslim.zip")

def digest(data):
    return hashlib.sha256(data).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def packages():
    archives = [INPUT / name for name in SOURCE_NAMES]
    hashes = {path.name: sha(path) for path in archives}
    with zipfile.ZipFile(archives[0]) as z, zipfile.ZipFile(archives[1]) as r1, zipfile.ZipFile(archives[2]) as r2:
        for archive in (z, r1, r2):
            require(archive.testzip() is None, "ZIP CRC failure")
            require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate ZIP member")
        base_manifest = z.read("Veri_17_1/integration_manifest.json")
        manifest = json.loads(base_manifest)
        one = json.loads(r1.read("00_manifest/revision_manifest.json"))
        prefix = "HAL_Akademik_17_1_Nihai_Ek_Teslim/"
        two = json.loads(r2.read(prefix + "manifest.json"))
        require((manifest["version"], one["version"], two["version"]) == ("17.1", "17.1-r1", "17.1-r2"),
                "Unexpected source versions")
        require(digest(base_manifest) == two["base_manifest"]["sha256"] and
                len(base_manifest) == two["base_manifest"]["bytes"], "Broken r2 canonical manifest link")
        require(hashes[archives[1].name] == two["prior_archive"]["sha256"] and
                archives[1].stat().st_size == two["prior_archive"]["bytes"], "Broken r2 to r1 link")
        for archive, root, entries in ((r1, "", one["files"]), (r2, prefix, two["files"])):
            for item in entries:
                data = archive.read(root + item["path"])
                require(len(data) == item["bytes"] and digest(data) == item["sha256"], item["path"])
        required = {"load_model_data.py", "feature_schema.json", "split_config.json", "fit_config.json",
                    "integration_manifest.json"}
        schema = json.loads(z.read("Veri_17_1/feature_schema.json"))["resolutions"]
        for spec in schema.values():
            required.update((spec["target_file"], spec["history_file"]))
        active_hashes = {}
        for name in sorted(required):
            archived = digest(z.read("Veri_17_1/" + name))
            local = sha(BASE / name)
            require(local == archived, f"Existing canonical file differs: {name}")
            active_hashes[name] = local
        require(active_hashes["load_model_data.py"] == manifest["loader_sha256"], "Incorrect loader fingerprint")
        for task in manifest["tasks"]:
            for name, checksum in task["files"].items():
                if name in active_hashes:
                    require(active_hashes[name] == checksum, "Base task hash mismatch: " + name)
    return hashes, active_hashes

def membership(start, end, intervals):
    return np.select([(start >= pd.Timestamp(lo)) & (end <= pd.Timestamp(hi))
                      for _, lo, hi in intervals], [name for name, _, _ in intervals], default="excluded")

def scan():
    schema = json.loads((BASE / "feature_schema.json").read_text())["resolutions"]
    splits = json.loads((BASE / "split_config.json").read_text())
    fit = json.loads((BASE / "fit_config.json").read_text())
    results = {}
    for resolution, width in {"daily": 91, "weekly": 207, "monthly": 100}.items():
        spec = schema[resolution]
        features = spec["base_X"]
        require(len(features) == len(set(features)) == width and not spec["experiments"]["E0"]["external_X"],
                "E0 width or external feature violation")
        allowed_calendar = {"target_month_number", "target_weekday", "target_iso_week", "target_year",
                            "target_day_of_year", "target_is_weekend"}
        historical_weekly = {"baseline_seasonal_min", "baseline_seasonal_max", "baseline_seasonal_mid"} if resolution == "weekly" else set()
        require(not any(c in spec["training_Y"] or c == "split" or
                    c.startswith(("usd_", "eur_", "diesel_", "tufe_", "tarimgfe_", "label_", "cv_"))
                    or (c.startswith("baseline_") and c not in historical_weekly)
                    or (c.startswith("target_") and c not in allowed_calendar and "month" not in c)
                    for c in features), "Forbidden E0 input")
        keys = ["series_id", "reference_date", "horizon"]
        names = [*keys, "target_start_date", "target_end_date", "label_available_at",
                 "split", "cv_fold_1", "cv_fold_2", "cv_fold_3", "target_observation_count",
                 "complete_archive_target", *spec["training_Y"]]
        if resolution == "monthly":
            names.append("target_observed_sections")
        if resolution == "weekly":
            names += ["seasonal_source_period_end", *sorted(historical_weekly)]
        frame = pd.read_parquet(BASE / spec["target_file"], columns=names)
        history = pd.read_parquet(BASE / spec["history_file"], columns=keys[:2])
        require(not frame.duplicated(keys).any() and not history.duplicated(keys[:2]).any()
                and not frame[keys].isna().any().any(), "Invalid primary key")
        require(pd.MultiIndex.from_frame(frame[keys[:2]]).isin(pd.MultiIndex.from_frame(history)).all(),
                "Missing historical feature key")
        origin = frame.reference_date
        if resolution == "weekly":
            seasonal_present = frame[list(historical_weekly)].notna().any(axis=1)
            require(frame.loc[seasonal_present, "seasonal_source_period_end"].lt(origin[seasonal_present]).all(),
                    "Seasonal feature is not available at origin")
        h = frame.horizon
        require(h.isin(range(1, {"daily":7,"weekly":4,"monthly":6}[resolution]+1)).all(), "Invalid horizon")
        one = pd.Timedelta(days=1)
        if resolution == "monthly":
            require(origin.dt.day.eq(1).all(), "Monthly origin is not first day")
            month = origin.dt.to_period("M")
            start = (month + h - 1).dt.to_timestamp()
            end = (month + h).dt.to_timestamp() - one
            begin, finish = start, end
        else:
            step = 1 if resolution == "daily" else 7
            start = origin + pd.to_timedelta((h-1)*step+1, unit="D")
            end = origin + pd.to_timedelta(h*step, unit="D")
            begin, finish = origin+one, origin+pd.Timedelta(days=7 if step==1 else 28)
        require(start.eq(frame.target_start_date).all() and end.eq(frame.target_end_date).all() and
                (end+one).eq(frame.label_available_at).all(), "Target window/access violation")
        require(frame["split"].replace({"": "excluded"}).eq(
                    membership(begin, finish, splits["sections"][resolution])).all(),
                f"Nominal membership differs: {resolution}")
        present = frame[spec["training_Y"]].notna().all(axis=1)
        y = frame.loc[present, spec["training_Y"]].to_numpy()
        require(np.isfinite(y).all() and (y > 0).all() and (y[:,0] <= y[:,1]).all(), "Invalid target price")
        quality = present.copy()
        if resolution == "weekly":
            quality &= frame.complete_archive_target & (frame.target_observation_count >= splits["quality"][resolution]["minimum_days"])
        if resolution == "monthly":
            rule = splits["quality"][resolution]
            quality &= frame.complete_archive_target & (frame.target_observation_count >=
                        np.ceil(((end-start).dt.days+1)*rule["minimum_calendar_ratio"])) & (
                        frame.target_observed_sections >= rule["minimum_sections"])
        cutoffs = fit[resolution]
        decisions = {}
        for i, (a,b,c,d) in enumerate(splits["cv"][resolution], 1):
            col = f"cv_fold_{i}"
            expected = membership(begin, finish, [("train",a,b),("validation",c,d)])
            require(frame[col].replace({"": "excluded"}).eq(expected).all(),
                    f"Fold membership violation: {resolution}/{i}")
            training = frame[col].eq("train") & quality
            cut = pd.Timestamp(cutoffs[col]["model_fit_date"])
            eval_rows = frame[col].eq("validation") & quality
            require(training.any() and eval_rows.any() and cut <= origin[eval_rows].min(), "Fold cutoff too late")
            decisions[str(i)] = {"training": int((training & frame.label_available_at.le(cut)).sum()),
                                 "full": int(eval_rows.sum()),
                                 "selection": int((eval_rows & frame.label_available_at.le(
                                     pd.Timestamp(cutoffs["final_validation"]["model_fit_date"]))).sum())}
        eval_rows = frame["split"].eq("validation") & quality
        decisions["validation"] = {"full": int(eval_rows.sum()),
                                   "selection": int((eval_rows & frame.label_available_at.le(
                                       pd.Timestamp(cutoffs["test_refit"]["model_fit_date"]))).sum())}
        results[resolution] = {"rows_scanned": len(frame), "history_keys": len(history),
                               "features": width, "counts": decisions}
    for key, counts in (("3",(7996,4746)),("validation",(7547,4346))):
        actual = results["monthly"]["counts"][key]
        require((actual["full"], actual["selection"]) == counts, f"Monthly label scope mismatch: {key}: {actual}")
    return results

if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    report = {"status": "FAILED"}
    try:
        report["zip_sha256"], report["canonical_hashes"] = packages()
        atomic_json(WORK / "package_integrity.json", report | {"status": "VERIFIED"})
        report["data"] = scan()
        report["status"] = "PASS"
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        atomic_json(WORK / "acceptance.json", report)
