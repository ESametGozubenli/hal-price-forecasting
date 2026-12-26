"""Expose the frozen product K-Means table without fitting or assigning clusters."""
from clustering.scripts import product_cluster_lookup
from . import integration_runtime as runtime
from .forecast_schema import clean

FEATURES = ("daily_log_volatility", "flat_day_rate", "large_move_rate", "annual_log_trend", "median_relative_spread")


def get_product_cluster(series_id):
    state = runtime.get_cluster_metadata(series_id)
    status = state["status"]
    result = {"series_id": series_id, "cluster_available": status == "AVAILABLE", "cluster_id": None,
              "cluster_label": None, "cluster_description": None, "reference_period_start": None,
              "reference_period_end": None, "clustering_model_id": "final-kmeans-k2",
              "features": None, "status": status, "reason_code": None if status == "AVAILABLE" else status}
    if status == "AVAILABLE":
        row = product_cluster_lookup.get_product_cluster(series_id, runtime.ROOT / "clustering/results/final/product_clusters.csv")
        if row["cluster_id"] != state["cluster_id"]:
            raise ValueError("Sabit küme katalogları uyuşmuyor")
        result.update(cluster_id=int(row["cluster_id"]), cluster_label=row["cluster_short_name"],
                      cluster_description=row["cluster_description"], reference_period_start=row["feature_window_start"],
                      reference_period_end=row["feature_window_end"], features={k: row[k] for k in FEATURES})
    return clean(result)
