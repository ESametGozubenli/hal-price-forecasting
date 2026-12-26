"""Read the historical product cluster catalog by its stable series identifier."""
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import pandas as pd

DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "results/final/product_clusters.csv"


@lru_cache(maxsize=4)
def _load_catalog(path):
    data = pd.read_csv(path, dtype={"series_id":"string", "cluster_id":"Int64"})
    records = data.astype(object).where(data.notna(), None).set_index("series_id", verify_integrity=True)
    return MappingProxyType(records.to_dict(orient="index"))


def get_product_cluster(series_id, catalog_path=DEFAULT_CATALOG):
    """Return the stored historical profile and window, or a lookup status."""
    if not isinstance(series_id, str) or not series_id.strip():
        return {"series_id": None, "cluster_status":"invalid_id"}
    key = series_id.strip()
    row = _load_catalog(Path(catalog_path).resolve()).get(key)
    if row is None:
        return {"series_id": key, "cluster_status":"not_found"}
    return {"series_id": key, **row}
