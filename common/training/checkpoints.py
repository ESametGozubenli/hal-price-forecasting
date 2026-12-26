"""Restartable, integrity-checked experiment records."""
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd

from common.training.artifacts import digest


def atomic_json(path,value):
    path=Path(path)
    tmp=path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,default=str,allow_nan=False),
                   encoding="utf-8")
    os.replace(tmp,path)


def identity(payload):
    return hashlib.sha256(json.dumps(payload,sort_keys=True,default=str,separators=(",",":")).encode()).hexdigest()


@contextmanager
def serial_lock(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    with (root/".training.lock").open("a+b") as file:
        file.seek(0,os.SEEK_END)
        if file.tell()==0:
            file.write(b"0")
            file.flush()
        file.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Başka bir eğitim oturumu çalışıyor") from exc
        try:
            yield
        finally:
            file.seek(0)
            if os.name=="nt":
                msvcrt.locking(file.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(file,fcntl.LOCK_UN)


class Journal:
    def __init__(self,root,payload):
        self.key=identity(payload)
        self.folder=Path(root)/self.key
        self.payload=payload
        self.folder.mkdir(parents=True,exist_ok=True)
        self.status=self.folder/"status.json"

    def write(self,status,**extra):
        atomic_json(self.status,{"experiment_id":self.key,"status":status,
                    "updated_at":datetime.now(timezone.utc).isoformat(),"identity":self.payload,**extra})

    def completed(self):
        try:
            status=json.loads(self.status.read_text(encoding="utf-8"))
            if status["status"]!="COMPLETED":
                return None
            result=self.folder/status["attempt"]
            hashes=status["files"]
            if not {"metadata.json","predictions.csv","grouped_metrics.csv","fold_result.json"}<=hashes.keys():
                return None
            for name,expected in hashes.items():
                if Path(name).name!=name or digest(result/name)!=expected:
                    return None
            return result
        except (OSError,ValueError,KeyError,TypeError):
            return None

    def start(self):
        attempt=f"attempt-{uuid4().hex}"
        self.write("RUNNING",attempt=attempt)
        return self.folder/attempt

    def complete(self,directory):
        hashes={file.name:digest(file) for file in directory.iterdir() if file.is_file()}
        if not {"metadata.json","predictions.csv","grouped_metrics.csv","fold_result.json"}<=hashes.keys():
            raise ValueError("Zorunlu fold çıktısı eksik")
        metadata=json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
        result=json.loads((directory/"fold_result.json").read_text(encoding="utf-8"))
        if (not isinstance(metadata.get("metrics"),dict) or not metadata["metrics"]
                or not result.get("run_id") or result.get("verified") is not True
                or (self.payload.get("stage")=="test" and "pipeline.joblib" not in hashes)):
            raise ValueError("Tamamlanma için metrik, doğrulama ve gerekli model kanıtı yok")
        self.write("COMPLETED",attempt=directory.name,files=hashes)


def progress(root, *,planned,started,current=None,session_skipped=0,selected=None):
    rows=[]
    resource_rows=[]
    for item in sorted(Path(root).glob("*/status.json")):
        try:
            state=json.loads(item.read_text(encoding="utf-8"))
        except (OSError,ValueError):
            continue
        tags=state["identity"]
        if selected is not None and state["experiment_id"] not in selected:
            continue
        if state["status"]=="COMPLETED":
            try:
                meta=json.loads((item.parent/state["attempt"]/"metadata.json").read_text(encoding="utf-8"))
                resource_rows.append({"experiment_id":state["experiment_id"],
                    **{field:meta.get(field) for field in ("seconds_fit","load_seconds","preprocessing_seconds",
                        "prediction_seconds","device_actual","model_bytes","tree_nodes")},
                    **meta.get("peak_resources",{})})
            except (OSError,KeyError,ValueError):
                pass
        rows.append({key:state.get(key) for key in ("experiment_id","status","updated_at","error")} |
                    {key:tags.get(key) for key in ("task","resolution","target_type","algorithm","experiment_group","fold")})
    frame=pd.DataFrame(rows)
    summary={key:sum(row["status"]==key for row in rows) for key in ("RUNNING","COMPLETED","FAILED","SKIPPED")}
    summary.update(planned=planned,reused=session_skipped,current=current,
                   elapsed_seconds=round((datetime.now(timezone.utc)-started).total_seconds(),2))
    atomic_json(Path(root)/"training_progress.json",summary)
    atomic_json(Path(root)/"failed_runs.json",[row for row in rows if row["status"]=="FAILED"])
    temporary=Path(root)/".experiment_registry.tmp"
    frame.to_csv(temporary,index=False,encoding="utf-8-sig")
    os.replace(temporary,Path(root)/"experiment_registry.csv")
    temporary=Path(root)/".resource_usage.tmp"
    pd.DataFrame(resource_rows).to_csv(temporary,index=False,encoding="utf-8-sig")
    os.replace(temporary,Path(root)/"resource_usage.csv")
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary
