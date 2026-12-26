"""Build the final HAL clustering release without refitting the chosen model."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.pipeline import Pipeline

from build_clustering_features import CORE, METADATA, load_prices

ORIGINAL = ("2020-10-27", "2025-10-26")
REFERENCE = ("2024-10-27", "2025-10-26")
INDEPENDENT = ("2025-10-27", "2026-10-26")
ROLLING = ("2021-10-27", "2026-10-26")
RULES = {1: (60, 25, 6, 1, 200), 5: (300, 125, 30, 4, 200)}
FEATURES_TR = ["Günlük log oynaklık", "Yatay gün oranı", "Büyük hareket oranı",
               "Yıllık log trend", "Göreli fiyat açıklığı"]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(frame, path, index=False):
    frame.to_csv(path, index=index, encoding="utf-8-sig")


def window_features(data, ids, window, years):
    first, last = map(pd.Timestamp, window)
    minimum_days, minimum_pairs, minimum_months, minimum_years, max_gap = RULES[years]
    grouped = dict(tuple(data.loc[data.date.between(first, last) & data.series_id.isin(ids)].groupby("series_id")))
    rows, audit = [], []
    small, large = np.log1p([.01, .10])
    for sid in ids:
        item = dict(series_id=sid, feature_window_start=window[0], feature_window_end=window[1])
        group = grouped.get(sid)
        if group is None:
            audit.append(dict(item, observation_count=0, consecutive_pair_count=0, valid_months=0,
                              valid_year_blocks=0, longest_gap_days=(last-first).days+1, status="no_observations"))
            continue
        dates = group.date
        gaps = dates.diff().dt.days
        changes = group.log_mid.diff()[gaps.eq(1)]
        months = group.groupby(dates.dt.to_period("M")).log_mid.agg(["size", "median"])
        monthly = months.loc[months["size"].ge(5), "median"]
        block = dates.dt.year - ((dates.dt.month < 10) | ((dates.dt.month == 10) & (dates.dt.day < 27))).astype(int)
        yearly = int(block.value_counts().ge(60).sum())
        longest = max((dates.iloc[0]-first).days, (last-dates.iloc[-1]).days,
                      int(gaps.dropna().max()-1) if len(group)>1 else 0)
        checks = dict(price_days=len(group)>=minimum_days, daily_pairs=len(changes)>=minimum_pairs,
                      valid_months=len(monthly)>=minimum_months, year_blocks=yearly>=minimum_years,
                      longest_gap_days=longest<=max_gap)
        failed = ",".join(name for name, passed in checks.items() if not passed)
        info = dict(item, observation_count=len(group), consecutive_pair_count=len(changes),
                    valid_months=len(monthly), valid_year_blocks=yearly, longest_gap_days=longest)
        audit.append(dict(info, status=failed or "eligible"))
        if failed:
            continue
        starts = monthly.index.to_timestamp()
        centers = starts + ((monthly.index+1).to_timestamp()-starts)/2
        t = (centers-first).total_seconds().to_numpy()/(365.2425*86400)
        rows.append(dict(item, daily_log_volatility=changes.std(ddof=1),
                         flat_day_rate=changes.abs().le(small).mean(),
                         large_move_rate=changes.abs().ge(large).mean(),
                         annual_log_trend=np.polyfit(t, monthly.to_numpy(), 1)[0],
                         median_relative_spread=((group.max_price-group.min_price)/group.mid).median()))
    features = pd.DataFrame(rows).set_index("series_id")
    if not np.isfinite(features[CORE].to_numpy()).all():
        raise ValueError("Nonfinite window features")
    return features, pd.DataFrame(audit).set_index("series_id")


def stats(frame, grouping):
    return (frame.groupby(grouping)[CORE]
            .agg(["count", "mean", "median", "min", "max", "std",
                  ("q25", lambda x: x.quantile(.25)), ("q75", lambda x: x.quantile(.75))])
            .stack(level=0, future_stack=True).rename_axis([*grouping, "feature"]).reset_index())


def plot_save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plots(directory, train, labels, scaler, model, names, annual, rolling, matrix):
    colors = ["#a64732", "#276c78"]
    x = scaler.transform(train[CORE])
    reducer = PCA(n_components=2).fit(x)
    points, centers = reducer.transform(x), reducer.transform(model.cluster_centers_)
    fig, ax = plt.subplots(figsize=(7.6, 5.1), layout="constrained")
    for k in range(2):
        ax.scatter(*points[labels.eq(k)].T, s=25, alpha=.8, color=colors[k], label=names[k]["cluster_short_name"])
        ax.scatter(*centers[k], s=170, marker="X", color=colors[k], edgecolor="black")
    ax.set(title="Nihai K-Means kümeleri ve merkezleri",
           xlabel=f"PC1 ({reducer.explained_variance_ratio_[0]:.1%})",
           ylabel=f"PC2 ({reducer.explained_variance_ratio_[1]:.1%})")
    ax.legend()
    plot_save(fig, directory, "kmeans_pca")
    tick = [names[k]["cluster_short_name"] for k in range(2)]
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    values = labels.value_counts().reindex([0, 1])
    ax.bar_label(ax.bar(tick, values, color=colors))
    ax.set(title="Tarihsel küme büyüklükleri", ylabel="Ürün serisi")
    plot_save(fig, directory, "cluster_sizes")

    fig, axs = plt.subplots(2, 3, figsize=(12, 6.2), layout="constrained")
    for column, title, ax in zip(CORE, FEATURES_TR, axs.flat):
        ax.boxplot([train.loc[labels.eq(k), column] for k in range(2)], tick_labels=tick)
        ax.set_title(title)
    axs.flat[-1].axis("off")
    fig.suptitle("Nihai kümelerde beş fiyat özelliğinin dağılımı")
    plot_save(fig, directory, "historical_feature_boxplots")

    fig, ax = plt.subplots(figsize=(9, 3.1), layout="constrained")
    im = ax.imshow(model.cluster_centers_, cmap="RdBu_r", vmin=-1.5, vmax=1.5)
    ax.set(xticks=range(5), xticklabels=FEATURES_TR, yticks=[0, 1], yticklabels=tick,
           title="Ölçeklendirilmiş küme merkezleri")
    ax.tick_params(axis="x", rotation=20)
    for k in range(2):
        for i in range(5):
            ax.text(i, k, f"{model.cluster_centers_[k,i]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Standart sapma birimi")
    plot_save(fig, directory, "standardized_centers")

    fig, axs = plt.subplots(2, 3, figsize=(12, 6.2), layout="constrained")
    for column, title, ax in zip(CORE, FEATURES_TR, axs.flat):
        for k in range(2):
            med = annual.loc[annual.cluster_id.eq(k)].groupby("period")[column].median().reindex(["reference","independent"])
            ax.plot(["Referans yıl","Bağımsız yıl"], med, "o-", color=colors[k], label=tick[k])
        ax.set_title(title)
    axs.flat[-1].axis("off")
    axs.flat[0].legend(fontsize=8)
    fig.suptitle("Eşit uzunluktaki yıllarda tarihsel grupların medyan fiyat özellikleri")
    plot_save(fig, directory, "annual_behavior")

    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained")
    axs[0].imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axs[0].text(j,i,str(matrix[i,j]), ha="center", va="center",
                        color="white" if matrix[i,j] > matrix.max()*.6 else "black")
    axs[0].set(xticks=[0,1], xticklabels=tick, yticks=[0,1], yticklabels=tick,
               xlabel="Kayan pencere", ylabel="Orijinal pencere", title="Küme geçişleri")
    positions = np.arange(2)
    axs[1].bar(positions-.17, matrix.sum(axis=1), .34, label="Orijinal")
    axs[1].bar(positions+.17, matrix.sum(axis=0), .34, label="Kayan")
    axs[1].set(xticks=positions, xticklabels=tick, ylabel="Seri", title="Ortak seri dağılımı")
    axs[1].legend()
    stays = int(np.trace(matrix))
    axs[2].bar_label(axs[2].bar(["Aynı küme","Küme değiştirdi"], [stays, int(matrix.sum())-stays]))
    axs[2].set(title="Üyelik değişimi", ylabel="Seri")
    plot_save(fig, directory, "rolling_transitions")

    fig, axs = plt.subplots(2, 3, figsize=(12.5, 6), layout="constrained")
    for column, title, ax in zip(CORE, FEATURES_TR, axs.flat):
        ax.hist(rolling[f"{column}_delta"], bins=15, color="#276c78")
        ax.axvline(0, color="black", lw=1)
        ax.set(title=title, xlabel="Yeni − eski", ylabel="Seri")
    axs.flat[-1].boxplot([rolling.old_assigned_distance, rolling.new_old_center_distance,
                         rolling.new_nearest_distance], tick_labels=["Eski merkez", "Yeni özellik, eski merkez", "Yeni en yakın"])
    axs.flat[-1].set(title="Merkez uzaklıkları", ylabel="Ölçeklenmiş Öklid uzaklığı")
    plot_save(fig, directory, "rolling_changes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, out = args.project, args.output
    models, results, figures = [out / "clustering" / name / "final" for name in ("models", "results", "plots")]
    for destination in (models, results, figures):
        destination.mkdir(parents=True, exist_ok=False)
    source = root / "data/common/hal_fiyatlari_clean.csv"
    frozen_path = root / "clustering/models/hal_kmeans_5y.joblib"
    candidate = root / "clustering/results/stage_05/candidate_KMeans_5y.joblib"
    source_hash, frozen_hash = sha(source), sha(frozen_path)
    if frozen_hash != sha(candidate):
        raise ValueError("Selected and frozen model files differ")
    bundle = joblib.load(frozen_path)
    model, scaler = bundle["model"], bundle["scaler"]
    if bundle["features"] != CORE or list(scaler.feature_names_in_) != CORE or model.n_clusters != 2:
        raise ValueError("Stored model specification differs from selected experiment")
    pipeline = Pipeline([("scaler", scaler), ("kmeans", model)])
    for filename, estimator in [("kmeans_model",model), ("scaler",scaler), ("clustering_pipeline",pipeline)]:
        joblib.dump(estimator, models / f"{filename}.joblib")
    data = load_prices(source)
    base = pd.read_csv(root / "clustering/results/stage_05_final/product_clusters.csv").set_index("series_id").sort_index()
    ids = base.index
    data_dir = root / "data/clustering/stage_04"
    train = pd.read_csv(data_dir / "core_5y.csv").set_index("series_id").loc[ids, CORE]
    labels = base.cluster
    if labels.value_counts().sort_values().tolist() != [35,55] or not np.array_equal(pipeline.predict(train), labels):
        raise ValueError("Original 90 assignments do not match")
    baseline, _ = window_features(data, ids, ORIGINAL, 5)
    np.testing.assert_allclose(baseline.loc[ids, CORE], train, rtol=1e-9, atol=1e-12)
    training_stats = stats(train.assign(cluster_id=labels), ["cluster_id"])
    save(training_stats, results / "cluster_profiles.csv")
    volatile = int(train.groupby(labels).large_move_rate.median().idxmax())
    names = {
        volatile: dict(cluster_code="VOLATILE", cluster_name="Yüksek fiyat hareketliliğine sahip ürünler",
                       cluster_short_name="Hareketli", cluster_description="Tarihsel pencerede daha sık büyük fiyat değişimleri gözlenen grup."),
        1-volatile: dict(cluster_code="RELATIVELY_STABLE", cluster_name="Görece istikrarlı fiyat davranışına sahip ürünler",
                         cluster_short_name="Görece sakin", cluster_description="Tarihsel pencerede yatay fiyat hareketleri daha sık gözlenen grup."),
    }
    write_json(models / "cluster_label_mapping.json", names)
    name_table = pd.DataFrame.from_dict(names, orient="index").rename_axis("cluster_id")
    centers = pd.concat({"scaled":pd.DataFrame(model.cluster_centers_, columns=CORE),
                         "original":pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=CORE)},
                        names=["units","cluster_id"]).reset_index()
    save(centers, results / "cluster_centers.csv")
    historical_cov = pd.read_csv(data_dir / "coverage_5y.csv").set_index("series_id")
    counts = historical_cov[["price_days","daily_pairs"]].rename(columns={"price_days":"observation_count","daily_pairs":"consecutive_pair_count"})
    app = historical_cov[METADATA[1:]].join(labels.astype("Int64").rename("cluster_id")).join(train).join(counts)
    app = app.join(name_table, on="cluster_id")
    app["cluster_status"] = np.select([app.cluster_id.notna(),historical_cov.core_status.ne("eligible")],
                                     ["assigned","insufficient_data"], default="not_assigned")
    app["cluster_description"] = np.select([app.cluster_status.eq("insufficient_data"),app.cluster_status.eq("not_assigned")],
        ["Tarihsel pencerede güvenilir küme ataması için yeterli veri bulunmadı.",
         "Bu seri onaylı modelin değerlendirme kapsamına dahil edilmedi."], default=app.cluster_description)
    app["feature_window_start"], app["feature_window_end"] = ORIGINAL
    app["coverage_reason"] = historical_cov.core_status
    save(app, results / "product_clusters.csv", index=True)
    save(app.loc[app.cluster_status.eq("insufficient_data")], results / "insufficient_data_products.csv", index=True)

    # Rules are inherited from the development plan before evaluating either new window.
    annual_ref, ref_audit = window_features(data, ids, REFERENCE, 1)
    annual_ind, ind_audit = window_features(data, ids, INDEPENDENT, 1)
    paired = annual_ref.index.intersection(annual_ind.index)
    prior = pd.read_csv(root / "clustering/results/stage_05_final/independent_stability.csv").set_index("series_id")
    if set(prior.index[prior.status.eq("eligible")]) != set(annual_ind.index):
        raise ValueError("Independent coverage differs from the registered one-year evaluation")
    np.testing.assert_allclose(annual_ind[CORE], prior.loc[annual_ind.index, CORE], atol=1e-12)
    for name, frame, coverage in [("reference",annual_ref,ref_audit),("independent",annual_ind,ind_audit)]:
        save(frame.join(coverage[["observation_count","consecutive_pair_count","valid_months"]])
             .join(labels.rename("cluster_id")), results / f"annual_{name}_features.csv", index=True)
    annual = pd.concat([frame.loc[paired, CORE].assign(period=name, cluster_id=labels.loc[paired])
                        for name,frame in [("reference",annual_ref),("independent",annual_ind)]])
    save(stats(annual, ["period","cluster_id"]), results / "annual_cluster_profiles.csv")
    annual_compare = annual_ref.loc[paired,CORE].add_suffix("_reference").join(
        annual_ind.loc[paired,CORE].add_suffix("_independent")).join(labels.rename("cluster_id"))
    for feature in CORE:
        annual_compare[f"{feature}_delta"] = annual_compare[f"{feature}_independent"]-annual_compare[f"{feature}_reference"]
    save(annual_compare, results / "annual_behavior_comparison.csv", index=True)
    save(ref_audit.add_prefix("reference_").join(ind_audit.add_prefix("independent_"))
         .assign(comparable=ids.isin(paired)), results / "annual_coverage_report.csv", index=True)

    rolling, roll_audit = window_features(data, ids, ROLLING, 5)
    common = rolling.index
    new = pd.Series(pipeline.predict(rolling[CORE]), index=common, name="new_cluster_id")
    old = labels.loc[common].rename("old_cluster_id")
    old_dist = model.transform(scaler.transform(train.loc[common, CORE]))
    new_dist = model.transform(scaler.transform(rolling[CORE]))
    idx = np.arange(len(common))
    assignment = base.loc[common, METADATA[1:]].join(old).join(new).assign(
        changed=old.ne(new), old_assigned_distance=old_dist[idx,old],
        new_old_center_distance=new_dist[idx,old], new_nearest_distance=new_dist[idx,new])
    assignment["old_cluster_name"] = old.map(name_table.cluster_name)
    assignment["new_cluster_name"] = new.map(name_table.cluster_name)
    for feature in CORE:
        assignment[f"{feature}_old"] = train.loc[common,feature]
        assignment[f"{feature}_new"] = rolling[feature]
        assignment[f"{feature}_delta"] = rolling[feature]-train.loc[common,feature]
    matrix = pd.crosstab(old,new).reindex(index=[0,1], columns=[0,1], fill_value=0)
    assert matrix.to_numpy().sum() == len(common)
    saved_counts = roll_audit[["observation_count","consecutive_pair_count"]]
    save(rolling.join(saved_counts), results / "rolling_5year_features.csv", index=True)
    save(assignment, results / "cluster_stability.csv", index=True)
    save(matrix, results / "cluster_transition_matrix.csv", index=True)
    save(roll_audit, results / "cluster_stability_coverage.csv", index=True)
    roll_app = base[METADATA[1:]].join(new.astype("Int64").rename("cluster_id")).join(name_table, on="cluster_id").join(rolling[CORE]).join(saved_counts)
    roll_app["cluster_status"] = np.where(roll_app.cluster_id.notna(),"assigned","insufficient_data")
    roll_app["feature_window_start"], roll_app["feature_window_end"] = ROLLING
    save(roll_app, results / "product_clusters_rolling_2026.csv", index=True)
    save(assignment[["old_cluster_id","new_cluster_id","old_cluster_name","new_cluster_name","changed"]],
         results / "rolling_5year_assignments.csv", index=True)
    metrics = dict(annual=dict(reference=len(annual_ref), independent=len(annual_ind), paired=len(paired),
                               paired_by_cluster={str(k):int(v) for k,v in labels.loc[paired].value_counts().items()}),
                   rolling=dict(original=len(ids), compared=len(common), excluded=len(ids)-len(common),
                                unchanged=int(old.eq(new).sum()), changed=int(old.ne(new).sum()),
                                retention_rate=float(old.eq(new).mean()), change_rate=float(old.ne(new).mean()),
                                ari=float(adjusted_rand_score(old,new)), matrix=matrix.to_numpy().tolist(),
                                distances=assignment[["old_assigned_distance","new_old_center_distance","new_nearest_distance"]]
                                .quantile([.5,.9,1]).to_dict()))
    write_json(results / "cluster_stability_metrics.json", metrics)
    geometry = scaler.transform(train)
    previous_ari = pd.read_csv(root / "clustering/results/stage_05/window_agreement.csv").query(
        "variant == 'core' and algorithm == 'KMeans'").iloc[0].ari_with_noise
    metadata = dict(model_name="HAL K-Means 5 yıl", algorithm="KMeans", k=2, parameters=model.get_params(),
                    training_start=ORIGINAL[0], training_end=ORIGINAL[1], training_series=len(ids),
                    feature_count=len(CORE), feature_order=CORE, scaler="StandardScaler",
                    eligibility=dict(observation_count=300, consecutive_pair_count=125, valid_months=30,
                                     prices_per_month=5, valid_year_blocks=4, prices_per_year_block=60, max_gap_days=200),
                    source=source.name, source_sha256=source_hash, frozen_bundle_sha256=frozen_hash,
                    silhouette=silhouette_score(geometry,labels), davies_bouldin=davies_bouldin_score(geometry,labels),
                    calinski_harabasz=calinski_harabasz_score(geometry,labels), development_windows_ari=previous_ari,
                    results_files=["../../results/final/cluster_stability_metrics.json",
                                   "../../results/stage_05_final/stability_metrics.json"],
                    python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                    pandas=pd.__version__, joblib=joblib.__version__, packaged_date="2026-12-02")
    write_json(models / "model_metadata.json", metadata)
    definitions = ["Örnek standart sapma, ardışık günlük log değişimler",
                   "Mutlak log değişim ≤ log(1,01) olan geçerli çiftlerin oranı",
                   "Mutlak log değişim ≥ log(1,10) olan geçerli çiftlerin oranı",
                   "Geçerli aylık log fiyat medyanlarına doğrusal eğim, log fiyat/yıl",
                   "Günlük (maks-min)/orta nokta değerinin medyanı"]
    write_json(models / "feature_schema.json",
               dict(missing_policy="reject", features=[dict(name=c,dtype="float64",definition=d)
                                                       for c,d in zip(CORE,definitions)]))
    plots(figures, train, labels, scaler, model, names, annual, assignment, matrix.to_numpy())
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
