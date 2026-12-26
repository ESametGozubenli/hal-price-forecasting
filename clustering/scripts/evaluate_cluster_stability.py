"""Evaluate the frozen five-year K-Means model on the independent year."""
import argparse
import hashlib
import json
from pathlib import Path

from build_clustering_features import CORE, load_prices
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

START = pd.Timestamp("2025-10-27")
END = pd.Timestamp("2026-10-26")


def summarize(group):
    dates = group.date
    gaps = dates.diff().dt.days
    changes = group.log_mid.diff()[gaps.eq(1)]
    months = group.groupby(dates.dt.to_period("M")).log_mid.agg(["size", "median"])
    monthly = months.loc[months["size"].ge(5), "median"]
    longest = max((dates.iloc[0] - START).days, (END - dates.iloc[-1]).days,
                  int(gaps.dropna().max() - 1) if len(dates) > 1 else 0)
    counts = {"price_days": len(group), "daily_pairs": len(changes),
              "valid_months": len(monthly), "longest_gap_days": longest}
    checks = {"price_days": len(group) >= 60, "daily_pairs": len(changes) >= 25,
              "valid_months": len(monthly) >= 6, "longest_gap_days": longest <= 200}
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        return counts, ",".join(failed), {}
    first = monthly.index.to_timestamp()
    centers = first + ((monthly.index + 1).to_timestamp() - first) / 2
    time = (centers - START).total_seconds().to_numpy() / (365.2425 * 86400)
    small, large = np.log1p([0.01, 0.10])
    features = dict(
        daily_log_volatility=changes.std(ddof=1),
        flat_day_rate=changes.abs().le(small).mean(),
        large_move_rate=changes.abs().ge(large).mean(),
        annual_log_trend=np.polyfit(time, monthly.to_numpy(), 1)[0],
        median_relative_spread=((group.max_price - group.min_price) / group.mid).median(),
    )
    return counts, "eligible", features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bundle", "assignments", "training_features", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    bundle = joblib.load(args.bundle)
    model, scaler = bundle["model"], bundle["scaler"]
    if bundle["features"] != CORE or model.n_clusters != 2:
        raise ValueError("Unexpected model or feature order")

    names = ["series_id", "product_id", "product_name", "category", "cluster", "cluster_name"]
    reference = pd.read_csv(args.assignments, usecols=names).sort_values("series_id")
    training = pd.read_csv(args.training_features).set_index("series_id").loc[reference.series_id, CORE]
    if not np.array_equal(model.predict(scaler.transform(training)), reference.cluster):
        raise ValueError("Frozen model does not reproduce original labels")
    source = load_prices(args.source)
    holdout = source.loc[source.date.between(START, END) &
                         source.series_id.isin(reference.series_id)]
    records = {}
    for series_id, group in holdout.groupby("series_id"):
        counts, status, features = summarize(group)
        records[series_id] = {**counts, "status": status, **features}
    audit = reference.join(pd.DataFrame.from_dict(records, orient="index"), on="series_id")
    audit["status"] = audit.status.fillna("no_observations")
    no_observations = audit.status.eq("no_observations")
    audit.loc[no_observations, ["price_days", "daily_pairs", "valid_months"]] = 0
    audit.loc[no_observations, "longest_gap_days"] = (END - START).days + 1
    eligible = audit.status.eq("eligible")
    if not eligible.any():
        raise ValueError("No eligible holdout series")
    clean = audit.loc[eligible, CORE]
    if not np.isfinite(clean.to_numpy()).all():
        raise ValueError("Nonfinite holdout features")
    transformed = scaler.transform(clean)
    predicted = model.predict(transformed)
    audit["holdout_cluster"] = pd.Series(predicted, index=clean.index, dtype="Int64")
    mapping = reference.drop_duplicates("cluster").set_index("cluster").cluster_name
    audit["holdout_cluster_name"] = audit.holdout_cluster.map(mapping)
    original = audit.loc[eligible, "cluster"].to_numpy()
    transition = pd.crosstab(original, predicted).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    reasons = audit.loc[~eligible, "status"].str.split(",").explode().value_counts()
    with args.source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    results = {
        "source_sha256": digest, "holdout_start": START.date().isoformat(),
        "holdout_end": END.date().isoformat(), "reference_series": len(reference),
        "eligible": int(eligible.sum()), "unchanged": int((original == predicted).sum()),
        "agreement": float((original == predicted).mean()),
        "ari": float(adjusted_rand_score(original, predicted)),
        "transition": transition.to_numpy().tolist(),
        "exclusion_reasons": {key: int(value) for key, value in reasons.items()},
        "eligible_categories": audit.loc[eligible, "category"].value_counts().to_dict(),
        "median_shift_in_training_sd": dict(zip(CORE, np.median(
            transformed - scaler.transform(training.loc[clean.index.map(audit.series_id)]), axis=0))),
    }
    args.output.mkdir(exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError("Output directory must be empty")
    audit.to_csv(args.output / "independent_stability.csv", index=False, encoding="utf-8-sig")
    reference.to_csv(args.output / "product_clusters.csv", index=False, encoding="utf-8-sig")
    serialized = json.dumps(results, ensure_ascii=False, indent=2)
    (args.output / "stability_metrics.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
