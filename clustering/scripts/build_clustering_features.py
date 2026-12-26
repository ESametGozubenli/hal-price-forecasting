"""Build the approved Stage 4 feature tables from the clean HAL file."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

LAST_DAY = pd.Timestamp("2025-10-26")
FIRST_DAYS = {3: pd.Timestamp("2022-10-27"), 5: pd.Timestamp("2020-10-27")}
CORE = ["daily_log_volatility", "flat_day_rate", "large_move_rate",
        "annual_log_trend", "median_relative_spread"]
METADATA = ["series_id", "product_id", "product_name", "category"]
DIAGNOSTICS = ["mean_absolute_log_change", "up_day_rate", "down_day_rate", "price_cv"]
SEASONS = [{12, 1, 2}, {3, 4, 5}, {6, 7, 8}, {9, 10, 11}]


def load_prices(path):
    columns = ["date", *METADATA, "unit", "min_price", "max_price"]
    data = pd.read_csv(path, usecols=columns, dtype={col: "string" for col in METADATA})
    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="raise")
    if data[["date", *METADATA]].isna().any().any() or data.duplicated(["series_id", "date"]).any():
        raise ValueError("Missing identifiers or duplicate series-date keys")
    prices = data[["min_price", "max_price"]]
    if (not np.isfinite(prices.to_numpy()).all() or
            not (data.min_price.gt(0) & data.max_price.ge(data.min_price) & data.unit.eq("kg")).all()):
        raise ValueError("Source contains invalid price observations")
    data["mid"] = (data.min_price + data.max_price) / 2
    data["log_mid"] = np.log(data.mid)
    return data.sort_values(["series_id", "date"])


def seasonality(monthly, time):
    month = monthly.index.month.to_numpy()
    years_per_month = pd.Series(month).value_counts()
    covered = sum(years_per_month.ge(2)) >= 8 and all(set(month) & season for season in SEASONS)
    if not covered:
        return np.nan, "insufficient_seasonal_coverage"
    base = np.column_stack([np.ones(len(time)), time])
    phase = 2 * np.pi * (month - 1) / 12
    full = np.column_stack([base, np.sin(phase), np.cos(phase)])
    y = monthly.to_numpy()
    base_coef, _, base_rank, _ = np.linalg.lstsq(base, y, rcond=None)
    full_coef, _, full_rank, _ = np.linalg.lstsq(full, y, rcond=None)
    sse_base = np.square(y - base @ base_coef).sum()
    if base_rank < 2 or full_rank < 4 or sse_base <= np.finfo(float).eps * max(1, np.dot(y, y)):
        return np.nan, "undefined_seasonal_fit"
    sse_full = np.square(y - full @ full_coef).sum()
    return float(np.clip(1 - sse_full / sse_base, 0, 1)), "eligible"


def build_window(data, years):
    start = FIRST_DAYS[years]
    window = data.loc[data.date.between(start, LAST_DAY)]
    labels = data.groupby("series_id", sort=True)[METADATA[1:]].first()
    records, audit = [], []
    grouped = window.groupby("series_id", sort=True)
    for series_id, labels_row in labels.iterrows():
        identity = {"series_id": series_id, **labels_row.to_dict()}
        if series_id not in grouped.groups:
            audit.append({**identity, "price_days": 0, "daily_pairs": 0, "valid_months": 0,
                          "valid_year_blocks": 0, "longest_gap_days": (LAST_DAY-start).days+1,
                          "core_status": "no_observations", "seasonality_status": "not_core_eligible"})
            continue
        group = grouped.get_group(series_id)
        dates = group.date
        gaps = dates.diff().dt.days
        changes = group.log_mid.diff()[gaps.eq(1)]
        months = group.groupby(dates.dt.to_period("M")).log_mid.agg(["size", "median"])
        monthly = months.loc[months["size"].ge(5), "median"]
        year_label = dates.dt.year - ((dates.dt.month < 10) |
                                     ((dates.dt.month == 10) & (dates.dt.day < 27))).astype(int)
        good_years = int(year_label.value_counts().ge(60).sum())
        longest_gap = max((dates.iloc[0] - start).days, (LAST_DAY - dates.iloc[-1]).days,
                          int(gaps.dropna().max() - 1) if len(dates) > 1 else 0)
        checks = {
            "price_days": len(group) >= 60 * years, "daily_pairs": len(changes) >= 25 * years,
            "valid_months": len(monthly) >= 6 * years, "year_blocks": good_years >= years - 1,
            "gap_days": longest_gap <= 200,
        }
        failed = [name for name, passed in checks.items() if not passed]
        review = {**identity, "price_days": len(group), "daily_pairs": len(changes),
                  "valid_months": len(monthly), "valid_year_blocks": good_years,
                  "longest_gap_days": longest_gap, "core_status": ",".join(failed) or "eligible",
                  "seasonality_status": "not_core_eligible"}
        audit.append(review)
        if failed:
            continue
        # Midpoints keep the true spacing between months, including months with no observations.
        month_starts = monthly.index.to_timestamp()
        next_months = (monthly.index + 1).to_timestamp()
        centers = month_starts + (next_months - month_starts) / 2
        time = (centers - start).total_seconds().to_numpy() / (365.2425 * 24 * 3600)
        small, large = np.log1p([0.01, 0.10])
        score, review["seasonality_status"] = seasonality(monthly, time)
        records.append({
            **identity,
            "daily_log_volatility": changes.std(ddof=1),
            "flat_day_rate": changes.abs().le(small).mean(),
            "large_move_rate": changes.abs().ge(large).mean(),
            "annual_log_trend": np.polyfit(time, monthly.to_numpy(), 1)[0],
            "median_relative_spread": ((group.max_price - group.min_price) / group.mid).median(),
            "seasonality_strength": score,
            "mean_absolute_log_change": changes.abs().mean(),
            "up_day_rate": changes.gt(small).mean(),
            "down_day_rate": changes.lt(-small).mean(),
            "price_cv": group.mid.std(ddof=1) / group.mid.mean(),
        })
    return pd.DataFrame(records), pd.DataFrame(audit)


def validate(all_features, audit):
    if not all_features.series_id.is_unique or not audit.series_id.is_unique:
        raise ValueError("Non-unique output series")
    if set(all_features.series_id) != set(audit.loc[audit.core_status.eq("eligible"), "series_id"]):
        raise ValueError("Feature rows disagree with eligibility audit")
    if not np.isfinite(all_features[CORE + DIAGNOSTICS].to_numpy()).all():
        raise ValueError("Missing or non-finite core features or diagnostics")
    rates = ["flat_day_rate", "large_move_rate", "up_day_rate", "down_day_rate", "seasonality_strength"]
    for column in rates:
        if not all_features[column].dropna().between(0, 1).all():
            raise ValueError(f"Out of range: {column}")
    if not np.allclose(all_features[["flat_day_rate", "up_day_rate", "down_day_rate"]].sum(axis=1), 1):
        raise ValueError("Direction rates must sum to one")
    present = all_features.loc[all_features.seasonality_strength.notna(), "series_id"]
    if set(present) != set(audit.loc[audit.seasonality_status.eq("eligible"), "series_id"]):
        raise ValueError("Seasonality rows disagree with eligibility audit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    with args.source.open("rb") as stream:
        print("SHA-256", hashlib.file_digest(stream, "sha256").hexdigest())
    data = load_prices(args.source)
    datasets = {}
    for years in FIRST_DAYS:
        features, audit = build_window(data, years)
        validate(features, audit)
        datasets[years] = features, audit
    core_ids = set.intersection(*(set(features.series_id) for features, _ in datasets.values()))
    seasonal_ids = set.intersection(*(set(features.loc[features.seasonality_strength.notna(), "series_id"])
                                      for features, _ in datasets.values()))
    args.output_dir.mkdir(exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError("Choose an empty output directory to preserve previous results")
    for years, (features, audit) in datasets.items():
        core = features[METADATA + CORE].assign(common_series=features.series_id.isin(core_ids))
        seasonal = features.dropna(subset=["seasonality_strength"])[METADATA + CORE + ["seasonality_strength"]]
        seasonal = seasonal.assign(common_series=seasonal.series_id.isin(seasonal_ids))
        diagnostics = features[METADATA + DIAGNOSTICS]
        for name, frame in {"core": core, "seasonal": seasonal, "diagnostics": diagnostics, "coverage": audit}.items():
            frame.to_csv(args.output_dir / f"{name}_{years}y.csv", index=False, encoding="utf-8-sig")
        print(f"{years}y core={len(core)}, seasonal={len(seasonal)}, excluded={len(audit)-len(core)}")
        print(audit["seasonality_status"].value_counts().to_dict())
        for feature, values in core[CORE].items():
            print(feature, "unique", values.nunique(), "range", values.min(), values.max())
        print("strong correlations:")
        corr = core[CORE].corr(method="spearman")
        for i, left in enumerate(CORE):
            for right in CORE[i+1:]:
                if abs(corr.loc[left, right]) >= .8:
                    print(left, right, round(corr.loc[left, right], 3))
    print(f"common core={len(core_ids)}, common seasonal={len(seasonal_ids)}")


if __name__ == "__main__":
    main()
