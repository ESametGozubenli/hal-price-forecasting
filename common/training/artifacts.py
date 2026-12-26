"""Create immutable run directories and serialize fitted preprocessing with a model."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def _sanitize(value):
    if isinstance(value,dict):
        return {str(k):_sanitize(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value,np.generic):
        return _sanitize(value.item())
    if isinstance(value,float) and not np.isfinite(value):
        return None
    if isinstance(value,(pd.Timestamp,datetime)):
        return value.isoformat()
    if value is pd.NA:
        return None
    return value


def write_json(path,data):
    Path(path).write_text(json.dumps(_sanitize(data),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def create_run(output):
    timestamp = datetime.now(timezone.utc)
    run_id = f"{timestamp:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    folder = Path(output)/run_id
    folder.mkdir(parents=True,exist_ok=False)
    write_json(folder/"RUN.json",dict(run_id=run_id,started_at=timestamp,status="running"))
    return folder,timestamp


def save_artifact(folder,pipeline,metadata,*,native=False):
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    target = folder/"pipeline.joblib"
    joblib.dump(pipeline,target)
    write_json(folder/"metadata.json",metadata)
    if native:
        estimator = pipeline.named_steps["model"]
        model = getattr(estimator,"estimator_",estimator)
        if type(model).__module__.startswith("catboost"):
            model.save_model(str(folder/"model.cbm"))
        elif type(model).__module__.startswith("xgboost"):
            model.save_model(str(folder/"model.ubj"))
        elif type(model).__module__.startswith("lightgbm"):
            model.booster_.save_model(str(folder/"model.txt"))
        else:
            raise ValueError("Bu algoritma için yerel model biçimi tanımlı değil")
    return target
