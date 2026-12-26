"""Spot-check published historical feature payloads directly against HAL observations."""
import numpy as np
import pandas as pd

from audit import HERE, SOURCE, KEY, read, write, DAY


def verify(value, expected, name, n, counts):
    np.testing.assert_allclose(value, expected, rtol=1e-6, atol=1e-5, equal_nan=True, err_msg=name)
    counts[name] = n


def select_samples(path, cols, latest="2025-04-30", n=2048):
    frame = pd.read_parquet(path, columns=cols)
    frame = frame[frame.reference_date.le(latest)]
    return frame.sample(min(len(frame), n), random_state=42).reset_index(drop=True)


def main():
    clean = pd.read_parquet(SOURCE / "clean_hal_daily.parquet",
                            columns=["date", "series_id", "min_price", "max_price", "mid_price"])
    daily = clean.set_index(["series_id", "date"])
    prices = ("min", "max", "mid")
    lag_dates = (1, 3, 7, 14, 30)
    windows = (7, 14, 30)
    cols = KEY + ["last_price_date", "days_since_last_record", "weekhistory_count_7d"]
    cols += [f"{p}_lag_{d}d" for p in prices for d in lag_dates]
    cols += [f"{p}_rolling_{stat}_{d}d" for p in prices for d in windows
             for stat in ("mean", "std", "min", "max", "count")]
    cols += [f"last_{p}_price" for p in prices]
    sample = select_samples(SOURCE / "common_weekly_features.parquet", cols)
    n = len(sample)
    values = {}
    for offset in range(1, 31):
        index = pd.MultiIndex.from_arrays([sample.series_id, sample.reference_date - offset * DAY])
        values[offset] = daily.reindex(index).to_numpy()
    checks = {}
    for j, p in enumerate(prices):
        for d in lag_dates:
            name = f"{p}_lag_{d}d"
            verify(sample[name], values[d][:, j], name, n, checks)
        for d in windows:
            dims = np.stack([values[offset][:, j] for offset in range(1, d + 1)], axis=1)
            obs = np.isfinite(dims).any(axis=1)
            for stat, func in (("mean", np.nanmean), ("std", np.nanstd), ("min", np.nanmin), ("max", np.nanmax)):
                data = np.full(n, np.nan)
                data[obs] = func(dims[obs], axis=1)
                name = f"{p}_rolling_{stat}_{d}d"
                verify(sample[name], data, name, n, checks)
            name = f"{p}_rolling_count_{d}d"
            verify(sample[name], np.isfinite(dims).sum(axis=1), name, n, checks)
    groups = {s: t.sort_values("date") for s, t in clean.groupby("series_id", sort=False)}
    for row in sample.itertuples(index=False):
        hist = groups[row.series_id]
        before = hist.date.searchsorted(row.reference_date, side="left")
        previous = hist.iloc[before - 1]
        assert before > 0 and row.last_price_date == previous.date
        assert row.days_since_last_record == (row.reference_date - previous.date).days
        assert np.allclose([row.last_min_price, row.last_max_price, row.last_mid_price],
                           [previous.min_price, previous.max_price, previous.mid_price], rtol=1e-6)
    checks["last_observation_and_price"] = n
    verify(sample.weekhistory_count_7d, np.isfinite(np.stack([values[d][:, 2] for d in range(1, 8)])).sum(axis=0),
           "weekhistory_count_7d", n, checks)
    monthly_group = clean.assign(month=clean.date.dt.to_period("M")).groupby(["series_id", "month"])["mid_price"].mean()
    month = select_samples(SOURCE / "classification_shared_monthly.parquet",
                           KEY + ["reference_month", "reference_period_mid_mean"], n=2048)
    index = pd.MultiIndex.from_arrays([month.series_id, (month.reference_date - DAY).dt.to_period("M")])
    source = monthly_group.reindex(index).to_numpy()
    ok = month.reference_period_mid_mean.notna()
    verify(month.loc[ok, "reference_period_mid_mean"], source[ok], "monthly_published_reference_mid",
           int(ok.sum()), checks)
    cal = select_samples(SOURCE / "common_monthly_features.parquet",
                         KEY + ["reference_year", "reference_month_number", "reference_month_sin", "reference_month_cos"])
    expected = cal.reference_date - DAY
    verify(cal.reference_year, expected.dt.year, "reference_year", len(cal), checks)
    verify(cal.reference_month_number, expected.dt.month, "reference_month_number", len(cal), checks)
    angle = 2 * np.pi * (expected.dt.month - 1) / 12
    verify(cal.reference_month_sin, np.sin(angle), "reference_month_sin", len(cal), checks)
    verify(cal.reference_month_cos, np.cos(angle), "reference_month_cos", len(cal), checks)
    write(HERE / "feature_probes.json", {"status": "verified", "weekly_history_origins": n,
                                        "monthly_common_origins": len(cal), "compared_cells": sum(checks.values()),
                                        "checks": checks})
    print("Independent history spot checks:", sum(checks.values()), "cells")


if __name__ == "__main__":
    main()

