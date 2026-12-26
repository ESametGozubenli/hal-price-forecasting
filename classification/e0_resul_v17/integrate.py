"""Read only audited inputs and bind them to the development overlays."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit import HERE, SOURCE, KEY, DAY, read, sha, write


def assemble(res):
    audit = read(HERE / "audit.json")["tasks"][res]
    assert audit["status"] == "verified"
    overlay = HERE / f"{res}_development_overlay.parquet"
    assert sha(overlay) == audit["overlay_sha256"]
    f = pd.read_parquet(overlay)
    daily = res == "daily"
    weekly_history = res != "monthly"
    res_parent = "weekly" if weekly_history else "monthly"
    common = SOURCE / f"common_{res_parent}_features.parquet"
    regression = SOURCE / ("weekly_4h" if weekly_history else "monthly_6h")
    regression = regression.with_name(regression.name + "_regression_dataset.parquet")
    features = audit["features"]
    common_names = set(pq.ParquetFile(common).schema.names)
    from_common = [col for col in features if col in common_names and col not in f]
    target_features = [col for col in features if col not in common_names and col != "horizon"]
    past = pd.read_parquet(common, columns=KEY + from_common + (["last_price_date"] if weekly_history else ["reference_month"]))
    f = f.merge(past, on=KEY, how="left", validate="many_to_one", indicator=True)
    assert f._merge.eq("both").all()
    f.drop(columns="_merge", inplace=True)
    del past
    if weekly_history:
        assert (f.last_price_date.isna() | (f.last_price_date < f.reference_date)).all()
        f.drop(columns="last_price_date", inplace=True)
        checks = {"seasonal_source_period_end": ["baseline_seasonal_min", "baseline_seasonal_max", "baseline_seasonal_mid"]}
    else:
        assert (pd.to_datetime(f.reference_month).dt.to_period("M") == (f.reference_date - DAY).dt.to_period("M")).all()
        f.drop(columns="reference_month", inplace=True)
        checks = {f"seasonal_source_{y}y_end": [f"{p}_target_month_{y}y_ago" for p in ("min", "max", "mid")]
                  for y in (1, 2)}
    key = KEY + ([] if daily else ["horizon"])
    columns = list(dict.fromkeys([*KEY, "horizon", *target_features, *checks, "target_start_date", "target_end_date"]))
    derived = pd.read_parquet(regression, columns=columns)
    if daily:
        derived = derived[derived.horizon.eq(1)].drop(columns="horizon")
    derived.rename(columns={"target_start_date": "reg_start", "target_end_date": "reg_end"}, inplace=True)
    f = f.merge(derived, on=key, how="left", validate="one_to_one", indicator=True)
    assert f._merge.eq("both").all() and f.reg_start.eq(f.target_start_date).all() and f.reg_end.eq(f.target_end_date).all()
    f.drop(columns=["_merge", "reg_start", "reg_end"], inplace=True)
    del derived
    for source, payload in checks.items():
        assert (f[source].isna() | (f[source] < f.reference_date)).all()
        assert f.loc[f[payload].notna().any(axis=1), source].notna().all()
    f.drop(columns=list(checks), inplace=True)
    definitions = dict(target_month_number=("month", f.target_start_date.dt.month),
                       target_weekday=("weekday", f.target_start_date.dt.dayofweek),
                       target_iso_week=("iso_week", f.target_start_date.dt.isocalendar().week),
                       target_year=("year", f.target_start_date.dt.year))
    for field, (_, expected) in definitions.items():
        assert f[field].eq(expected).all(), field
    numeric = [c for c in features if c not in ("series_id", "category")]
    changes = 0
    for c in numeric:
        original = f[c].to_numpy(dtype=float)
        assert not np.isinf(original).any(), c
        compact = original.astype("float32")
        assert np.allclose(original, compact, rtol=1e-6, atol=1e-8, equal_nan=True), c
        changes += int(np.count_nonzero(np.isfinite(original) & (original != compact)))
        f[c] = compact
    assert len(f) == audit["development_rows_saved"] and not f.duplicated(key).any()
    return f, {"rows": len(f), "features": features, "keys": key,
               "verified_sources": [str(common), str(regression)], "numeric_float32_changes": changes,
               "missing_by_feature": {c: int(f[c].isna().sum()) for c in features},
               "date_checks": ["history prior to origin", "seasonal periods end before origin", "known target calendar only",
                               "one-to-one key match"]}


if __name__ == "__main__":
    state = {}
    for res, item in read(HERE / "audit.json")["tasks"].items():
        if item["status"] == "verified":
            try:
                f, report = assemble(res)
                path = HERE / f"{res}_development.parquet"
                f.to_parquet(path, index=False, compression="zstd")
                state[res] = {"status": "verified", "sha256": sha(path), **report}
                print(res, len(f), len(report["features"]), flush=True)
                del f
            except (AssertionError, KeyError, ValueError) as exc:
                import traceback
                traceback.print_exc()
                state[res] = {"status": "blocked", "error": str(exc)}
            write(HERE / "integration.json", state)

