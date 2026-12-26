"""Candidate construction and validate-before-activate transactions."""
from contextlib import contextmanager
from datetime import datetime,timedelta
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys
import uuid
import pandas as pd

from .sources import ZONE, clean_hal, parse_fx, parse_hal


def digest(path):
    with path.open("rb") as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        with tmp.open("w",encoding="utf8") as sink:
            json.dump(value,sink,ensure_ascii=False,indent=2,allow_nan=False,default=str)
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        if f.tell()==0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("UPDATE_LOCKED") from exc
        try:
            yield
        finally:
            f.seek(0)
            if os.name=="nt":
                msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(f,fcntl.LOCK_UN)


def open_snapshot(root, pointer):
    descriptor=read(pointer)
    path=root/descriptor["manifest"]
    if not path.resolve().is_relative_to(root.resolve()) or digest(path)!=descriptor["manifest_sha256"]:
        raise ValueError("Snapshot manifest bütünlüğü")
    m=read(path)
    for file,checksum in m["files"].items():
        data=(path.parent/file).resolve()
        if not data.is_relative_to(path.parent.resolve()) or digest(data)!=checksum:
            raise ValueError("Snapshot dosya bütünlüğü")
    return path.parent,m


def merge(old, new, keys, prices):
    if old.duplicated(keys).any():
        raise ValueError("Tekrarlı tarihsel anahtar")
    occupied={tuple(row[k] for k in keys):tuple(row[k] for k in prices) for row in old[[*keys,*prices]].to_dict("records")}
    fresh={}
    conflicts=[]
    for row in new:
        key=tuple(row[k] for k in keys)
        values=tuple(row[k] for k in prices)
        if key in occupied:
            if occupied[key]!=values:
                conflicts.append({"key":key,"old":occupied[key],"new":values,
                                  "source_sha256":row.get("source_sha256"),"reason":"SOURCE_CORRECTION_QUARANTINED"})
        elif key in fresh and values!=tuple(fresh[key][k] for k in prices):
            conflicts.append({"key":key,"new":values,"reason":"NEW_KEY_CONFLICT_QUARANTINED"})
        else:
            fresh.setdefault(key,row)
    for item in conflicts:
        if item["reason"]=="NEW_KEY_CONFLICT_QUARANTINED":
            fresh.pop(item["key"],None)
    additions=pd.DataFrame(fresh.values())
    joined=pd.concat([old,additions],ignore_index=True) if not additions.empty else old.copy()
    if joined.duplicated(keys).any():
        raise ValueError("Tekrarlı birleşik anahtar")
    return joined.sort_values(keys).reset_index(drop=True),len(additions),conflicts


def _catalog(hal, original, sid, end):
    cat=original.set_index("series_id",verify_integrity=True).copy()
    stats=hal.groupby("series_id").date.agg(first_observation_date="min",last_observation_date="max",observed_record_count="size",observed_day_count="nunique")
    cat.update(stats)
    added=hal.groupby("series_id").size().sub(original.set_index("series_id").observed_record_count).fillna(0)
    cat["update_record_count"]=added.clip(lower=0).astype(int)
    for n in (7,14,30):
        cat[f"observations_{n}d"]=hal.loc[hal.date.gt(end-pd.Timedelta(days=n))].groupby("series_id").size().reindex(cat.index,fill_value=0)
    cat["data_age_days"]=(end-cat.last_observation_date).dt.days
    cat["data_snapshot_date"]=end
    cat["snapshot_id"]=sid
    assert len(cat)==231 and cat.product_id.nunique()==220 and cat.cluster_available.sum()==90
    return cat.reset_index()


def build(root, pointer, events, raw, as_of, *, replay=False):
    previous,m=open_snapshot(root,pointer)
    hal=pd.read_parquet(previous/"hal_observations.parquet")
    fx=pd.read_parquet(previous/"fx_observations.parquet")
    catalog=pd.read_parquet(previous/"product_catalog.parquet")
    hp=[]; fp=[]; rejects=[]
    positives=sorted([e for e in events if e["status"]=="OBSERVED_DATA"],key=lambda e:e["available_at"])
    for evt in positives:
        file=(raw/evt["raw_file"]).resolve()
        if not file.is_relative_to(raw.resolve()) or digest(file)!=evt["sha256"]:
            raise ValueError("Ham veri bütünlüğü")
        day=evt["observation_date"]
        if evt["source"]=="hal":
            _, rows=parse_hal(file.read_bytes(),day)
            accepted, rejected=clean_hal(rows,catalog,evt)
            hp.extend(accepted);rejects.extend(rejected)
        else:
            _,values=parse_fx(file.read_bytes(),day)
            fp.append({"fx_observation_date":pd.Timestamp(day),"fx_available_date":pd.Timestamp(evt["available_at"]),**values,
                       "source_kind":"audited_replay_xml" if replay else "automatic_tcmb_xml","source_sha256":evt["sha256"]})
    hal, hn, hc=merge(hal,hp,["series_id","date"],["min_price","max_price"])
    fx, fn, fc=merge(fx,fp,["fx_observation_date"],["usd_try","eur_try"])
    end=hal.date.max()
    fxend=fx.fx_observation_date.max()
    # The source cut and right to use a row can differ. Never authorize a future midnight.
    floor=pd.Timestamp(as_of.date())
    ceiling=end+pd.Timedelta(days=1)
    if not replay and "available_at" in hal:
        ceiling=max(ceiling,hal.available_at.max().ceil("D"))
    ceiling=min(ceiling,floor)
    prior_ceiling=pd.Timestamp(m.get("origin_ceiling",pd.Timestamp(m["hal_end"])+pd.Timedelta(days=1)))
    month=floor.replace(day=1)
    if end < month-pd.offsets.MonthBegin(1):
        month=ceiling.replace(day=1)
    prior_month=pd.Timestamp(m.get("forecast_origins",{}).get("monthly",prior_ceiling.replace(day=1)))
    diag={"hal_added":hn,"fx_currency_added":fn*2,"rejected":rejects,"conflicts":hc+fc}
    if not hn and not fn and ceiling<=prior_ceiling and month<=prior_month and not replay:
        return None,diag
    dates={e["observation_date"]:e for e in events if e["source"]=="fx"}
    covered=fxend
    while (covered+pd.Timedelta(days=1)).date()<=as_of.date():
        nxt=covered+pd.Timedelta(days=1)
        if dates.get(nxt.date().isoformat(),{}).get("status")!="CONFIRMED_NO_PUBLICATION":
            break
        covered=nxt
    scope=root/"data/integration"/("replay_snapshots" if replay else "snapshots")
    sid=("replay-" if replay else "")+as_of.strftime("%Y%m%dT%H%M%S")+"-"+uuid.uuid4().hex[:8]
    out=scope/sid
    out.mkdir(parents=True,exist_ok=False)
    cal=previous/"hal_publication_calendar.csv"
    old_cal=pd.read_csv(cal)
    cache_calendar=pd.DataFrame(events)
    # Previously unknown dates only close on corroborated accepted clean observations.
    warning=dict(m["publication_uncertainty"])
    admitted=set(hal.date.dt.strftime("%Y-%m-%d"))
    unresolved={e["observation_date"] for e in events if e["source"]=="hal"
                and e["status"]!="OBSERVED_DATA" and pd.Timestamp(e["observation_date"])<=end}
    warning["unknown_dates"]=sorted((set(warning["unknown_dates"])|unresolved)-admitted)
    warning["source_status_counts"]=[
        {"source":s,"status":x,"n":int(v)} for (s,x),v in cache_calendar.groupby(["source","status"]).size().items()] if not cache_calendar.empty else []
    for warning_month in sorted(k for k in warning if len(k)==7):
        if isinstance(warning[warning_month],dict) and "unknown_days" in warning[warning_month]:
            warning[warning_month]={**warning[warning_month],"unknown_days":sum(d.startswith(warning_month) for d in warning["unknown_dates"])}
    hal.to_parquet(out/"hal_observations.parquet",index=False)
    fx.to_parquet(out/"fx_observations.parquet",index=False)
    _catalog(hal,catalog,sid,end).to_parquet(out/"product_catalog.parquet",index=False)
    old_cal.to_csv(out/"hal_publication_calendar.csv",index=False)
    cache_calendar.to_csv(out/"source_publication_calendar.csv",index=False)
    atomic(out/"merge_diagnostics.json",diag)
    if (previous/"fx_publication_calendar.csv").is_file():
        (out/"fx_publication_calendar.csv").write_bytes((previous/"fx_publication_calendar.csv").read_bytes())
    def date(t):return pd.Timestamp(t).date().isoformat()
    manifest=m|{"snapshot_id":sid,"previous_snapshot":m["snapshot_id"],"created_at":as_of.isoformat(),
        "hal_end":date(end),"fx_end":date(fxend),"fx_coverage_through":date(covered),"hal_rows":len(hal),
        "fx_pair_days":len(fx),"fx_currency_records":len(fx)*2,"hal_added":hn,"fx_currency_added":fn*2,
        "display_date":as_of.date().isoformat(),"origin_ceiling":date(ceiling),"monthly_origin_ceiling":date(month),
        "forecast_origins":{"daily":date(ceiling),"weekly":date(ceiling),"monthly":date(month)},
        "has_arrival_metadata":"available_at" in hal,"publication_uncertainty":warning,"replay":replay,
        "validation_policy":"Candidate cache and PASS receipt required before atomic pointer publication",
        "model_identity_hashes":m.get("model_identity_hashes") or {
            k:digest(root/k) for k in ["regression/models/final_regression/manifest.json","classification/models/final_classification/manifest.json","configs/integration/feature_dtypes.json"]},
        "sources":m.get("sources",{})|{f"raw/{e['raw_file']}":e["sha256"] for e in events if e.get("raw_file")},
        "files":{f.name:digest(f) for f in out.iterdir() if f.is_file()}}
    atomic(out/"manifest.json",manifest)
    descriptor={"manifest":(out/"manifest.json").relative_to(root).as_posix(),"manifest_sha256":digest(out/"manifest.json")}
    atomic(out/"candidate_pointer.json",descriptor)
    return out,diag


def validate_and_promote(root, folder, active, status, *, activate):
    candidate=folder/"candidate_pointer.json"
    descriptor=read(candidate)
    _,m=open_snapshot(root,candidate)
    env={k:v for k,v in os.environ.items() if k not in ("PYTHONPATH","HAL_INTEGRATION_ROOT","HAL_FORECAST_CACHE")}
    env["HAL_INFERENCE_CONFIG"]=str(candidate)
    receipt=folder/"validation_receipt.json"
    if receipt.exists():
        raise ValueError("Aday daha önce doğrulandı")
    cmd=[sys.executable,"-B","-m","automation.verify_candidate",str(receipt)]
    with (folder/"validation.log").open("w",encoding="utf8") as log:
        proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while True:
                status(stage="VALIDATING",worker_pid=proc.pid, candidate=m["snapshot_id"])
                try:
                    exit_code=proc.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)
            raise
    if exit_code!=0:
        raise RuntimeError("CANDIDATE_VALIDATION_FAILED")
    r=read(receipt)
    expected=root/"data/integration/forecast_cache"/m["snapshot_id"]/"forecasts.sqlite3"
    if r["state"]!="PASS" or r["snapshot_id"]!=m["snapshot_id"] or r["manifest_sha256"]!=descriptor["manifest_sha256"] or digest(expected)!=r["cache_sha256"]:
        raise ValueError("Aday doğrulama kaydı")
    if activate:
        _, current=open_snapshot(root,active)
        if current["snapshot_id"]!=m["previous_snapshot"]:
            raise ValueError("Etkin snapshot işlem sırasında değişti")
        atomic(active,descriptor)
    return r

