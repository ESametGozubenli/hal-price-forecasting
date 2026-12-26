"""Checks for the fixed HAL model and the generated final catalog."""
import importlib.util
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get("HAL_PROJECT_ROOT", ROOT))
DELIVERY = Path(os.environ.get("HAL_CLUSTER_DELIVERY", ROOT))
MODELS = DELIVERY / "clustering/models/final"
RESULTS = DELIVERY / "clustering/results/final"
MODULE = DELIVERY / "scripts/product_cluster_lookup.py"
if not MODULE.exists():
    MODULE = PROJECT / "clustering/scripts/product_cluster_lookup.py"
spec = importlib.util.spec_from_file_location("product_cluster_lookup", MODULE)
lookup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lookup)


@pytest.fixture(scope="module")
def baseline():
    original = pd.read_csv(PROJECT / "clustering/results/stage_05_final/product_clusters.csv")
    features = pd.read_csv(PROJECT / "data/clustering/stage_04/core_5y.csv").set_index("series_id")
    return original, features.loc[original.series_id]


def test_reloaded_estimators_match_frozen_model(baseline):
    original, features = baseline
    pipeline = joblib.load(MODELS / "clustering_pipeline.joblib")
    model = joblib.load(MODELS / "kmeans_model.joblib")
    scaler = joblib.load(MODELS / "scaler.joblib")
    frozen = joblib.load(PROJECT / "clustering/models/hal_kmeans_5y.joblib")
    names = frozen["features"]
    assert model.n_clusters == 2 and model.get_params() == frozen["model"].get_params()
    assert list(scaler.feature_names_in_) == names
    np.testing.assert_array_equal(model.cluster_centers_, frozen["model"].cluster_centers_)
    for field in ("mean_", "scale_", "var_", "n_samples_seen_"):
        np.testing.assert_array_equal(getattr(scaler, field), getattr(frozen["scaler"],field))
    np.testing.assert_array_equal(pipeline.predict(features[names]), original.cluster)
    np.testing.assert_array_equal(model.predict(scaler.transform(features[names])), original.cluster)
    assert original.cluster.value_counts().sort_values().tolist() == [35,55]


@pytest.mark.parametrize("invalid", ["missing_column","wrong_order","nan","inf"])
def test_pipeline_rejects_invalid_features(baseline, invalid):
    _, features = baseline
    pipeline = joblib.load(MODELS / "clustering_pipeline.joblib")
    fields = list(pipeline.feature_names_in_)
    row = features.iloc[:1][fields].copy()
    if invalid == "missing_column":
        row = row.iloc[:,:-1]
    elif invalid == "wrong_order":
        row = row[fields[::-1]]
    else:
        row.iloc[0,0] = np.nan if invalid == "nan" else np.inf
    with pytest.raises(ValueError):
        pipeline.predict(row)


def test_catalog_and_lookup(baseline):
    original, _ = baseline
    path = RESULTS / "product_clusters.csv"
    catalog = pd.read_csv(path).set_index("series_id")
    assert len(catalog) == 231 and catalog.index.is_unique
    np.testing.assert_array_equal(catalog.loc[original.series_id,"cluster_id"], original.cluster)
    no_cluster = catalog.loc[catalog.cluster_status.eq("insufficient_data")]
    assert len(no_cluster) == 141 and no_cluster.cluster_id.isna().all()
    label = lookup.get_product_cluster(original.series_id.iloc[0], path)
    assert label["cluster_status"] == "assigned" and label["feature_window_end"] == "2025-10-26"
    label = lookup.get_product_cluster(no_cluster.index[0], path)
    assert label["cluster_id"] is None and label["cluster_status"] == "insufficient_data"
    assert lookup.get_product_cluster("",path)["cluster_status"] == "invalid_id"
    assert lookup.get_product_cluster(None,path)["cluster_status"] == "invalid_id"
    assert lookup.get_product_cluster("unknown_series_for_test",path)["cluster_status"] == "not_found"


def test_stability_counts_and_transition():
    metrics = json.loads((RESULTS/"cluster_stability_metrics.json").read_text(encoding="utf-8"))
    annual = pd.read_csv(RESULTS/"annual_behavior_comparison.csv")
    rolling = pd.read_csv(RESULTS/"cluster_stability.csv")
    coverage = pd.read_csv(RESULTS/"cluster_stability_coverage.csv")
    assert len(annual) == metrics["annual"]["paired"]
    m = metrics["rolling"]
    matrix = pd.crosstab(rolling.old_cluster_id,rolling.new_cluster_id).reindex(index=[0,1],columns=[0,1],fill_value=0)
    np.testing.assert_array_equal(matrix,m["matrix"])
    assert matrix.to_numpy().sum() == len(rolling) == m["compared"]
    assert (~rolling.changed).sum() == m["unchanged"]
    assert rolling.changed.sum() == m["changed"]
    assert len(coverage) - len(rolling) == m["excluded"]
    assert set(rolling.series_id) == set(coverage.loc[coverage.status.eq("eligible"),"series_id"])


def test_final_figures_are_rendered_pngs():
    folder = DELIVERY / "clustering/plots/final"
    for name in ("kmeans_pca","cluster_sizes","historical_feature_boxplots","standardized_centers",
                 "annual_behavior","rolling_transitions","rolling_changes"):
        with Image.open(folder / f"{name}.png") as image:
            assert image.format == "PNG" and image.width >= 1000 and image.height >= 500
            image.verify()
