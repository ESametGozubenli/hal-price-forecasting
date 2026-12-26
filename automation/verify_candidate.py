"""Build and verify a candidate cache in a fresh inference process."""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
from common.inference import forecast_service as service
from .snapshot import atomic,digest

responses=service.populate_cache()
assert len(responses)==231
counts={"series":len(responses),"price_outputs":0,"midpoints":0,"direction_outputs":0,
        "cluster":0,"all_supervised":0,"all_ml":0,"reordered":0}
for value in responses.values():
    json.dumps(value,allow_nan=False)
    counts["cluster"]+=bool(value["clustering"]["cluster_available"])
    counts["all_supervised"]+=value["status"]=="AVAILABLE"
    counts["all_ml"]+=value["status"]=="AVAILABLE" and value["clustering"]["cluster_available"]
    for task,entry in value["availability"].items():
        assert entry["status"] not in {"INFERENCE_ERROR","FEATURE_SCHEMA_ERROR","MODEL_UNAVAILABLE","MISSING_REQUIRED_FEATURE"},(task,entry)
        origin=entry.get("forecast_origin")
        for field,inclusive in (("last_observation_date",False),("fx_available_date",True)):
            if origin and entry.get(field):
                data=pd.Timestamp(entry[field]); t=pd.Timestamp(origin)
                assert data<=t if inclusive else data<t
    for mode,rows in value["regression"].items():
        assert len(rows)=={"daily":7,"weekly":4,"monthly":6}[mode]
        for row in rows:
            low,high,mid=(row[k] for k in ("predicted_min","predicted_max","predicted_mid"))
            counts["price_outputs"]+=int(low is not None)+int(high is not None)
            counts["midpoints"]+=mid is not None
            counts["reordered"]+=row["min_max_reordered"]
            if mid is None:
                assert low is None or high is None
            else:
                assert 0<=low<=high and np.isclose(mid,(low+high)/2)
    for mode,rows in value["classification"].items():
        assert len(rows)=={"short_term":1,"weekly":4,"monthly":6}[mode]
        for row in rows:
            if row["predicted_class_id"] is not None:
                counts["direction_outputs"]+=1
                assert row["predicted_class_id"] in (0,1,2)
                probs=row["probabilities"]
                assert set(probs)=={"DOWN","FLAT","UP"} and abs(sum(probs.values())-1)<1e-6
            else:assert row["probabilities"] is None and row["predicted_class"] is None
assert counts["cluster"]==90
cache=service._cache()
with closing(sqlite3.connect(cache.path)) as db:
    assert db.execute("PRAGMA integrity_check").fetchone()==("ok",)
    assert db.execute("SELECT count(*) FROM forecasts").fetchone()==(231,)
for sid,value in responses.items():
    assert cache.get(service._cache_key(sid,service._origin_options({})))==value
meta=service._snapshot()
mem=psutil.Process().memory_info()
atomic(Path(sys.argv[1]),{"state":"PASS","snapshot_id":meta["snapshot_id"],"manifest_sha256":meta["manifest_sha256"],
    "cache_sha256":digest(cache.path),"counts":counts,"peak_ram_bytes":getattr(mem,"peak_wset",mem.rss),
    "model_fits":0,"preprocessing_fits":0})
