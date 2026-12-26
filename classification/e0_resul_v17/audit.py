"""Independent development-only audit and strict split overlay for Resul v17."""
import hashlib
import io
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PROJECT = next((root for root in HERE.parents if (root / "common" / "training").is_dir()),
               Path(os.environ.get("HAL_ML_PROJECT", str(Path(__file__).resolve().parents[2]))))
SOURCE = PROJECT / "data/regression/burak_17_1/source"
ARCHIVE_NAME = "17_Resul_Siniflandirma_Cok_Ufuklu (2).zip"
ARCHIVE = next((candidate for candidate in (HERE / "source_archive" / ARCHIVE_NAME,
                PROJECT.parent / ARCHIVE_NAME) if candidate.is_file()), PROJECT.parent / ARCHIVE_NAME)
KEY = ["series_id", "reference_date"]
START = pd.Timestamp("2016-01-04")
END = pd.Timestamp("2026-10-26")
DAY = pd.Timedelta(days=1)
MAP = {"daily": ("7day", "weekly", (2, 3, 5), 3),
       "weekly": ("4week", "weekly", (2, 3, 5), 3),
       "monthly": ("6month", "monthly", (3, 5, 10), 5)}
MONTHLY_RENAME = dict(zip(
    ("origin_year", "origin_month", "origin_month_sin", "origin_month_cos"),
    ("reference_year", "reference_month_number", "reference_month_sin", "reference_month_cos")))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mask(begin, end, lower, upper):
    return begin.ge(lower) & end.le(upper)


def totals(clean, series):
    n = (END - START).days + 1
    date_index = (clean.date - START).dt.days.to_numpy()
    series_index = series.get_indexer(clean.series_id)
    cents = clean[["min_price", "max_price"]].to_numpy() * 100
    assert np.allclose(cents, np.rint(cents), atol=1e-7, rtol=0)
    prices = np.zeros((len(series), n + 1), dtype=np.int64)
    counts = np.zeros_like(prices)
    prices[series_index, date_index + 1] = np.rint(cents).astype("int64").sum(axis=1)
    counts[series_index, date_index + 1] = 1
    return prices.cumsum(axis=1), counts.cumsum(axis=1)


def windows(prefix, ids, first, last):
    n = prefix.shape[1] - 1
    ia = ((first - START).dt.days).to_numpy().clip(0, n)
    ib = ((last - START).dt.days + 1).to_numpy().clip(0, n)
    return prefix[ids, ib] - prefix[ids, ia]


def sections(prefix, ids, first, last):
    return sum((windows(prefix, ids, first + offset * DAY,
                        (first + (offset + 6) * DAY).where(first + (offset + 6) * DAY <= last, last))
                > 0).astype("int8") for offset in (0, 7, 14, 21, 28))


def distribution(values):
    return {str(k): int(v) for k, v in values.value_counts().sort_index().items()}


def source_snapshot():
    paths = [PROJECT / "data/common/hal_fiyatlari_clean.csv",
             PROJECT / "regression/models/final_regression/manifest.json",
             PROJECT / "reports/final_regression/NIHAI_REGRESYON_KAPANIS_RAPORU.md"]
    paths += list((PROJECT / "configs").glob("*.json"))
    paths += [SOURCE / n for n in ["clean_hal_daily.parquet", "feature_schema.json", "split_config.json",
                                   "fit_config.json", "common_weekly_features.parquet", "common_monthly_features.parquet",
                                   "classification_shared_weekly.parquet", "classification_shared_monthly.parquet",
                                   "classification_shared_first_7d.parquet", "weekly_4h_regression_dataset.parquet",
                                   "monthly_6h_regression_dataset.parquet"]]
    old = HERE.parent / "regression_close_work/protected.json"
    if old.is_file():
        previous = read(old)["protected"]
        prioritize = [p for p in previous if Path(p).name in {"manifest.json", "kmeans_model.joblib",
                      "clustering_pipeline.joblib", "model_metadata.json"}]
        paths += [Path(p) for p in prioritize]
    return {str(p): sha(p) for p in dict.fromkeys(paths) if p.is_file()}


def audit_one(res, z, names, clean, series, price, count, split, dates, delivered, current):
    slug, parent, thresholds, main = MAP[res]
    daily, monthly = res == "daily", res == "monthly"
    horizons = 1 if daily else (6 if monthly else 4)
    key = KEY + ["horizon"]
    raw_cols = key + ["product_id", "category", "unit", "reference_start_date", "reference_end_date",
        "target_start_date", "target_end_date", "label_available_at", "target_observation_count",
        "reference_observation_count", "reference_mid_price_mean", "target_mid_price_mean",
        "split", "horizon_split", "all_horizons_observed", "full_window_inside_split",
        *[f"direction_label_pct{k}" for k in thresholds]]
    raw = pd.read_parquet(io.BytesIO(z.read(names[f"classification_{slug}_dataset.parquet"])), columns=raw_cols)
    calendar = ["target_start_date", "target_end_date", "label_available_at"]
    canonical = pd.read_parquet(SOURCE / f"classification_shared_{parent}.parquet",
                                columns=key + calendar + ["category", "unit"])
    if daily:
        canonical = canonical[canonical.horizon.eq(1)].reset_index(drop=True)
    identity = clean[["series_id", "product_id", "category", "unit"]].drop_duplicates()
    assert not identity.series_id.duplicated().any()
    lookup = identity.set_index("series_id")
    diag = {"zip_rows": len(raw), "duplicate_keys": int(raw.duplicated(key).sum()),
            "canonical_rows": len(canonical)}
    pd.testing.assert_frame_equal(raw[key + calendar + ["category", "unit"]].reset_index(drop=True),
                                  canonical, check_dtype=False, check_like=True)
    pd.testing.assert_series_equal(raw.product_id, raw.series_id.map(lookup.product_id),
                                   check_dtype=False, check_names=False)
    assert not diag["duplicate_keys"] and raw.horizon.isin(range(1, horizons + 1)).all()
    del canonical
    origin = raw.reference_date
    ref_begin = origin - (pd.offsets.MonthBegin(1) if monthly else 7 * DAY)
    ref_end = origin - DAY
    if monthly:
        assert origin.dt.is_month_start.all()
        start = (origin.dt.to_period("M") + (raw.horizon - 1).to_numpy()).dt.to_timestamp()
        end = start + pd.offsets.MonthEnd(0)
    else:
        start, end = origin + pd.to_timedelta(raw.horizon * 7 - 6, unit="D"), origin + pd.to_timedelta(raw.horizon * 7, unit="D")
    for x, name in [(start, "target_start_date"), (end, "target_end_date"), (end + DAY, "label_available_at"),
                    (ref_begin, "reference_start_date"), (ref_end, "reference_end_date")]:
        assert raw[name].eq(x).all(), name
    begin = origin + DAY if res == "weekly" else start
    finish = origin + (28 * DAY) if res == "weekly" else end
    periods = split["sections"][res]
    _, _, dev_end = periods[1]
    dev = finish.le(dev_end)
    target_known = end.le(dev_end)  # no exact labels scored beyond development
    f = raw.loc[target_known].reset_index(drop=True)
    dev = dev.loc[target_known].reset_index(drop=True)
    begin, finish = [v.loc[target_known].reset_index(drop=True) for v in (begin, finish)]
    del raw
    ids = series.get_indexer(f.series_id)
    assert (ids >= 0).all()
    t0, t1 = f.target_start_date, f.target_end_date
    r0, r1 = f.reference_start_date, f.reference_end_date
    tc, rc = windows(count, ids, t0, t1), windows(count, ids, r0, r1)
    ts, rs = windows(price, ids, t0, t1), windows(price, ids, r0, r1)
    target_gap = int(np.count_nonzero(tc != f.target_observation_count.fillna(0)))
    ref_gap = int(np.count_nonzero(rc != f.reference_observation_count.fillna(0)))
    diag.update(development_target_rows=len(f), target_count_mismatches=target_gap,
                reference_count_mismatches=ref_gap)
    assert target_gap == 0 and ref_gap == 0
    for a, b, c, name in [(rs, rc, f.reference_mid_price_mean, "reference"),
                           (ts, tc, f.target_mid_price_mean, "target")]:
        expected = np.divide(a, b * 200, out=np.zeros(len(f)), where=b > 0)
        discrepant = c.notna() & ~np.isclose(expected, c.fillna(0), rtol=1e-6, atol=1e-5)
        diag[f"{name}_published_mean_mismatch"] = int(discrepant.sum())
    if monthly:
        enough = ((rc >= np.ceil(.4 * ((r1 - r0).dt.days + 1))) & (sections(count, ids, r0, r1) >= 3)
                  & (tc >= np.ceil(.4 * ((t1 - t0).dt.days + 1))) & (sections(count, ids, t0, t1) >= 3)
                  & r0.ge(START) & t1.le(END))
    else:
        enough = rc >= 4
        for h in range(horizons):
            enough &= windows(count, ids, f.reference_date + (7 * h + 1) * DAY,
                              f.reference_date + (7 * h + 7) * DAY) >= 4
    positive = (rc > 0) & (tc > 0) & (rs > 0) & (ts > 0)
    denominator = rs * tc
    numerator = 100 * (ts * rc - denominator)
    diag["thresholds"] = {}
    for threshold in thresholds:
        exact = np.select([numerator < -threshold * denominator, numerator > threshold * denominator], [0, 2], default=1)
        col = f"direction_label_pct{threshold}"
        given = f[col]
        mismatch = given.notna() & (~positive | ~given.isin([0, 1, 2]) | given.ne(exact))
        fixable_unpublished = enough & positive & dev & given.isna()
        diag["thresholds"][str(threshold)] = {"raw_labeled": int(given.notna().sum()),
            "missing_but_eligible": int(fixable_unpublished.sum()), "wrong": int(mismatch.sum()),
            "wrong_on_eligible": int((mismatch & enough & dev).sum()),
            "exact_boundary_eligible": int((enough & positive & dev & (np.abs(numerator) == threshold * denominator)).sum())}
        # Do not override labels the provider has withheld when a shared mean was absent.
        assert not (mismatch & enough & dev).any(), "Yayımlanmış uygun etiketler yeniden üretilemedi"
    nominal = {part: mask(begin, finish, lo, hi) for part, lo, hi in periods[:2]}
    if daily:
        diag["7_day_memberships_missing_from_28_day_zip"] = int(sum((sel & f.split.ne(part)).sum()
                                                                     for part, sel in nominal.items()))
        stricter_code = f.reference_observation_count.ge(4) & f.target_observation_count.ge(4)
    elif monthly:
        stricter_code = f.reference_observation_count.ge(10) & f.target_observation_count.ge(10)
    else:
        stricter_code = f.reference_observation_count.ge(4) & f.target_observation_count.ge(4)
    diag["raw_count_gate_admits_ineligible_development_rows"] = int((stricter_code & ~enough & dev).sum())
    cat = ["series_id", "category"]
    ds = delivered["daily_7d" if daily else res]
    original = ds["model_input_columns"]
    features = [MONTHLY_RENAME.get(c, c) if monthly else c for c in original]
    allow = set(current[parent]["base_X"])
    assert len(set(features)) == len(features) and set(features) <= allow
    assert set(ds["forbidden_in_model_input"]).isdisjoint(features) and ds["enabled_experiments"]["E0"] == []
    assert set(cat) <= set(features) and ("horizon" in features) != daily
    good = enough & f[f"direction_label_pct{main}"].notna()
    diag["nominal_before_label_cut"] = {part: int((good & sel).sum()) for part, sel in nominal.items()}
    dates = {name: d["model_fit_date"] for name, d in dates[res].items()}
    folds = {}
    keep = pd.Series(False, index=f.index)
    for name, lo, hi, a, b, score_cut in [
        (f"cv_fold_{i}", *period, dates["final_validation"])
        for i, period in enumerate(split["cv"][res], 1)] + [
        ("final_validation", *periods[0][1:], *periods[1][1:], dates["test_refit"])]:
        train_rows, val_rows = mask(begin, finish, lo, hi) & good, mask(begin, finish, a, b) & good
        fit = dates[name]
        cutoff = f.loc[val_rows, "reference_date"].min()
        assert cutoff >= pd.Timestamp(fit), (res, name, cutoff, fit)
        train = train_rows & f.label_available_at.le(fit)
        val = val_rows & f.label_available_at.le(score_cut)
        assert f.loc[train, "reference_date"].lt(fit).all()
        f[name] = np.select([train, val], [1, 2], default=0).astype("int8")
        keep |= train | val
        folds[name] = {"train_dates": [lo, hi], "validation_dates": [a, b],
                       "first_eligible_validation_origin": str(cutoff.date()), "fit_cutoff": fit,
                       "selection_cutoff": score_cut, "late_train": int((train_rows & ~train).sum()),
                       "late_validation": int((val_rows & ~val).sum()), "train_rows": int(train.sum()),
                       "validation_rows": int(val.sum()),
                       "train_classes": distribution(f.loc[train, f"direction_label_pct{main}"]),
                       "validation_classes": distribution(f.loc[val, f"direction_label_pct{main}"])}
        assert len(folds[name]["train_classes"]) == len(folds[name]["validation_classes"]) == 3
        assert f.loc[val, "horizon"].nunique() == horizons
    diag["folds"] = folds
    diag["features"] = features
    diag["threshold"] = main
    diag["development_rows_saved"] = int(keep.sum())
    for threshold in thresholds:
        diag["thresholds"][str(threshold)]["final_validation"] = distribution(
            f.loc[f.final_validation.eq(2), f"direction_label_pct{threshold}"])
    base = [*key, "category", "target_start_date", "target_end_date", "label_available_at"]
    if monthly:
        full_last = f.reference_date + pd.offsets.MonthEnd(6)
        monthly_begin = f.reference_date
        complete = f.loc[good].groupby(KEY, sort=False).horizon.transform("size").eq(6).reindex(f.index, fill_value=False)
        diag["full_six_month_main_accessible"] = int((keep & f.final_validation.eq(2) & complete
            & mask(monthly_begin, full_last, *periods[1][1:]) & (full_last + DAY).le(dates["test_refit"])).sum())
    overlay = f.loc[keep, base + list(folds) + [f"direction_label_pct{main}"]].rename(
        columns={f"direction_label_pct{main}": "label"})
    overlay["label"] = overlay.label.astype("int8")
    if daily:
        overlay.drop(columns="horizon", inplace=True)
    return diag, overlay


def main():
    start = time.monotonic()
    before = HERE / "protected_before.json"
    if not before.exists():
        write(before, source_snapshot())
    baseline = read(before)
    assert baseline == {p: sha(Path(p)) for p in baseline}
    clean = pd.read_parquet(SOURCE / "clean_hal_daily.parquet")
    cols = ["date", "series_id", "product_id", "category", "unit", "min_price", "max_price"]
    unaffected = pd.read_csv(PROJECT / "data/common/hal_fiyatlari_clean.csv", usecols=cols, parse_dates=["date"])
    pd.testing.assert_frame_equal(clean[cols].reset_index(drop=True), unaffected[cols], check_dtype=False)
    assert not clean.duplicated(["series_id", "date"]).any()
    assert clean.date.min() == START and clean.date.max() == END
    assert clean.has_observation.all() and clean.unit.eq("kg").all()
    assert set(clean.category) == {"Sebze", "Meyve", "İthal Ürünler"}
    assert clean.min_price.gt(0).all() and clean.max_price.ge(clean.min_price).all()
    series = pd.Index(clean.series_id.unique())
    price, count = totals(clean, series)
    split, dates, current = (read(SOURCE / name) for name in ["split_config.json", "fit_config.json", "feature_schema.json"])
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        names = {n.rsplit("/", 1)[-1]: n for n in z.namelist() if not n.endswith("/")}
        assert len(names) == sum(not n.endswith("/") for n in z.namelist())
        delivered = json.loads(z.read(names["classification_feature_schema.json"]))["resolutions"]
        listing = [{"name": n, "bytes": z.getinfo(n).file_size,
                    "sha256": hashlib.sha256(z.read(n)).hexdigest()} for n in names.values()]
        out = {"zip": {"name": ARCHIVE.name, "bytes": ARCHIVE.stat().st_size, "sha256": sha(ARCHIVE),
                       "entries": listing, "internal_sha_list": False},
               "clean": {"rows": len(clean), "series": len(series), "categories": distribution(clean.category)},
               "tasks": {}}
        for res in MAP:
            print("Denetim", res, flush=True)
            try:
                report, overlay = audit_one(res, z, names, clean, series, price, count, split, dates,
                                            delivered, current["resolutions"])
                p = HERE / f"{res}_development_overlay.parquet"
                overlay.to_parquet(p, index=False)
                out["tasks"][res] = {"status": "verified", "overlay_sha256": sha(p), **report}
                print(res, report["development_rows_saved"], report["thresholds"], flush=True)
            except (AssertionError, KeyError, ValueError) as exc:
                out["tasks"][res] = {"status": "blocked", "error": str(exc)}
                import traceback
                traceback.print_exc()
            write(HERE / "audit.json", out)
    out["seconds"] = time.monotonic() - start
    write(HERE / "audit.json", out)


if __name__ == "__main__":
    main()



