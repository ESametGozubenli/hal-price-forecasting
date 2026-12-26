"""Run Stage 5 clustering comparisons on development windows."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

CORE = ["daily_log_volatility", "flat_day_rate", "large_move_rate",
        "annual_log_trend", "median_relative_spread"]
VARIANTS = {
    "core": ("core", CORE),
    "reduced": ("core", [column for column in CORE if column != "large_move_rate"]),
    "seasonal_control": ("seasonal", CORE),
    "seasonal": ("seasonal", CORE + ["seasonality_strength"]),
}
SEED = 42


def candidates(x):
    for k in range(2, 8):
        yield "KMeans", {"k": k}, KMeans(n_clusters=k, n_init=20, random_state=SEED)
        for covariance in ("diag", "full"):
            yield "GMM", {"k": k, "covariance": covariance}, GaussianMixture(
                n_components=k, covariance_type=covariance, n_init=5, random_state=SEED)
        for linkage in ("ward", "average", "complete"):
            yield "Agglomerative", {"k": k, "linkage": linkage}, AgglomerativeClustering(
                n_clusters=k, linkage=linkage)
    for minimum in (4, 6):
        distances = NearestNeighbors(n_neighbors=minimum).fit(x).kneighbors(x)[0][:, -1]
        for quantile in (.50, .65, .80, .90, .95):
            eps = float(np.quantile(distances, quantile))
            yield "DBSCAN", {"min_samples": minimum, "eps": eps, "quantile": quantile}, DBSCAN(
                eps=eps, min_samples=minimum)


def evaluate(x, labels):
    inliers = labels != -1
    counts = pd.Series(labels[inliers]).value_counts().sort_index()
    metrics = {
        "clusters": len(counts), "sizes": json.dumps(counts.to_dict()),
        "min_size": int(counts.min()) if len(counts) else 0,
        "noise": int((~inliers).sum()), "noise_rate": float((~inliers).mean()),
    }
    if 2 <= len(counts) < int(inliers.sum()):
        values, groups = x[inliers], labels[inliers]
        metrics.update(silhouette=silhouette_score(values, groups),
                       davies_bouldin=davies_bouldin_score(values, groups),
                       calinski_harabasz=calinski_harabasz_score(values, groups))
    return metrics


def save_plot(frame, x, scores, labels, out, years, variant):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    kmeans = scores[scores.algorithm.eq("KMeans")]
    axes[0].plot(kmeans.k, kmeans.inertia, "o-")
    axes[0].set(title="K-Means Elbow", xlabel="Küme sayısı", ylabel="Inertia")
    for minimum in (4, 6):
        distances = NearestNeighbors(n_neighbors=minimum).fit(x).kneighbors(x)[0][:, -1]
        axes[1].plot(np.sort(distances), label=f"min_samples={minimum}")
    axes[1].set(title="DBSCAN k-distance", xlabel="Sıralı seri", ylabel="Mesafe")
    axes[1].legend(fontsize=8)
    if labels is not None:
        pca = PCA(n_components=2)
        projected = pca.fit_transform(x)
        for label in np.unique(labels):
            selected = labels == label
            axes[2].scatter(*projected[selected].T, label=f"{label} ({selected.sum()})", s=22)
        axes[2].set(title="En iyi tam kapsam adayı",
                    xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%})",
                    ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
        axes[2].legend(fontsize=8)
    fig.suptitle(f"{years} yıllık pencere · {variant} · {len(frame)} seri")
    fig.savefig(out / f"{variant}_{years}y.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    all_scores, profiles, assignments = [], [], []
    for variant, (source, columns) in VARIANTS.items():
        for years in (3, 5):
            frame = pd.read_csv(args.features / f"{source}_{years}y.csv")
            frame = frame.loc[frame.common_series].sort_values("series_id").reset_index(drop=True)
            scaler = StandardScaler()
            x = scaler.fit_transform(frame[columns])
            rows, fitted = [], {}
            for index, (algorithm, params, model) in enumerate(candidates(x)):
                start = perf_counter()
                labels = model.fit_predict(x)
                elapsed = perf_counter() - start
                row = dict(variant=variant, years=years, index=index, algorithm=algorithm,
                           parameters=json.dumps(params), n=len(x), seconds=elapsed, **evaluate(x, labels))
                row.update(k=params.get("k"), inertia=getattr(model,"inertia_",None))
                if algorithm == "GMM":
                    row.update(bic=model.bic(x), aic=model.aic(x), converged=bool(model.converged_))
                rows.append(row)
                fitted[index] = (model, labels)
            scores = pd.DataFrame(rows)
            eligible = scores[scores.silhouette.notna() & scores.min_size.ge(5) &
                              scores.noise_rate.le(.20) & scores.converged.ne(False)]
            for name, group in eligible.groupby("algorithm"):
                winner = group.sort_values(["silhouette","noise_rate","davies_bouldin"],
                                           ascending=[False, True, True]).iloc[0]
                model, labels = fitted[winner["index"]]
                identity = {"variant": variant, "years": years, "algorithm": name}
                meta = frame[["series_id","product_id","product_name","category"]].copy()
                assignments.append(meta.assign(**identity, cluster=labels))
                joined = frame[columns].assign(cluster=labels)
                profile = joined.groupby("cluster").median().reset_index()
                profiles.append(profile.assign(**identity, size=pd.Series(labels).value_counts().reindex(profile.cluster).to_numpy()))
                if variant == "core" and name in {"KMeans", "GMM"}:
                    joblib.dump({"features": columns, "scaler": scaler, "model": model},
                                args.output / f"candidate_{name}_{years}y.joblib")
            complete = eligible[eligible.noise.eq(0)].sort_values("silhouette", ascending=False)
            chart_labels = fitted[complete.iloc[0]["index"]][1] if len(complete) else None
            save_plot(frame, x, scores, chart_labels, args.output, years, variant)
            all_scores.append(scores)
    pd.concat(all_scores, ignore_index=True).to_csv(args.output / "experiments.csv", index=False)
    pd.concat(profiles, ignore_index=True).to_csv(args.output / "profiles.csv", index=False)
    assigned = pd.concat(assignments, ignore_index=True)
    assigned.to_csv(args.output / "candidate_assignments.csv", index=False, encoding="utf-8-sig")
    proposed = assigned.loc[assigned.variant.eq("core") & assigned.years.eq(5) &
                            assigned.algorithm.eq("KMeans")].copy()
    if len(proposed) and proposed.cluster.nunique() == 2:
        rankings = pd.concat(profiles, ignore_index=True)
        rankings = rankings.loc[rankings.variant.eq("core") & rankings.years.eq(5) &
                                rankings.algorithm.eq("KMeans")].sort_values("large_move_rate", ascending=False)
        names = dict(zip(rankings.cluster, ["Daha oynak, büyük hareketleri sık",
                                            "Daha sık yatay, büyük hareketleri seyrek"]))
        proposed["cluster_name"] = proposed.cluster.map(names)
        proposed.to_csv(args.output / "proposed_product_clusters.csv", index=False, encoding="utf-8-sig")
    stability = []
    for (variant, algorithm), group in assigned.groupby(["variant","algorithm"]):
        paired = group.pivot(index="series_id", columns="years", values="cluster").dropna()
        if paired.empty or 3 not in paired.columns or 5 not in paired.columns:
            continue
        clean = paired.loc[paired.ne(-1).all(axis=1)]
        stability.append(dict(variant=variant, algorithm=algorithm, n=len(paired),
                              ari_with_noise=adjusted_rand_score(paired[3],paired[5]),
                              non_noise_n=len(clean),
                              ari_non_noise=adjusted_rand_score(clean[3],clean[5])
                              if len(clean)>1 else np.nan))
    pd.DataFrame(stability).to_csv(args.output / "window_agreement.csv", index=False)


if __name__ == "__main__":
    main()

