"""Sandbox-only collection, publication and separate Istanbul scheduler."""
import argparse
from datetime import datetime,timedelta
import json
import os
from pathlib import Path
from time import perf_counter,sleep
import httpx

from .snapshot import atomic,build,lock,open_snapshot,read,validate_and_promote
from .sources import ZONE,collect

ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/"configs/automation_baseline_identity.json").is_file():
    raise RuntimeError("Etkin sistem için doğrulanmış başlangıç kimliği gerekli")
POINTER=ROOT/"configs/integration/inference_snapshot.json"
CONFIG=ROOT/"configs/automation/automation_config.json"
REPORT=ROOT/"reports/automation"
STATUS=REPORT/"automation_status.json"
RAW=ROOT/"data/integration/source_evidence"
JOURNAL=REPORT/"publication_journal.json"


def clock():
    return datetime.now(ZONE)


def planned(kind, manifest, events, config, now):
    end=datetime.fromisoformat(manifest["hal_end" if kind=="hal" else "fx_end"]).date()
    cap=config["query_cap_per_source"]
    last={e["observation_date"]:e for e in events if e["source"]==kind}
    day=now.date()
    forward=[end+timedelta(days=i) for i in range(1,(day-end).days+1)]
    back=[day-timedelta(days=i) for i in range(1,config["lookback_days"]+1)]
    unknown=manifest["publication_uncertainty"]["unknown_dates"] if kind=="hal" else []
    available=forward+back+[datetime.fromisoformat(d).date() for d in unknown]
    due=[]
    for d in dict.fromkeys(available):
        key=d.isoformat()
        entry=last.get(key,{})
        if not entry or now-datetime.fromisoformat(entry["retrieved_at"]) >= timedelta(hours=3):
            due.append((entry.get("retrieved_at",""),d))
    return [d.isoformat() for _,d in sorted(due,key=lambda item:(item[0],-item[1].toordinal()))[:cap]]


def run(mode,config,*,dry=False,no_fetch=False,now=None,opener=None):
    now=now or clock()
    started=perf_counter()
    selected=["hal","fx"] if mode in ("collect","update") else [mode]
    _,manifest=open_snapshot(ROOT,POINTER)
    journal=read(JOURNAL) if JOURNAL.exists() else []
    plan={kind:planned(kind,manifest,journal,config,now) for kind in selected}
    if dry:
        return {"state":"DRY_RUN","planned":plan,"active_snapshot_id":manifest["snapshot_id"]}
    with lock(ROOT/"logs/automation/update.lock"):
        _,manifest=open_snapshot(ROOT,POINTER)
        journal=read(JOURNAL) if JOURNAL.exists() else []
        prior=read(STATUS) if STATUS.exists() else {}
        state={"pid":os.getpid(),"started_at":now.isoformat(),"active_snapshot_id":manifest["snapshot_id"],
               "last_update_attempt":now.isoformat(),"last_successful_update":prior.get("last_successful_update"),
               "last_update_error_code":None,"checkpoints":[]}
        def status(**kwargs):
            if kwargs.get("stage") and (not state["checkpoints"] or state["checkpoints"][-1]!=kwargs["stage"]):
                state["checkpoints"].append(kwargs["stage"])
            state.update(kwargs,heartbeat=clock().isoformat())
            atomic(STATUS,state)
        times=[]
        for minute in config["schedule"]:
            hour,m=map(int,minute.split(":"))
            when=now.replace(hour=hour,minute=m,second=0,microsecond=0)
            times.append(when if when>now else when+timedelta(days=1))
        status(stage="COLLECTING",next_scheduled_update=min(times).isoformat() if times else None)
        new=[]
        try:
            if not no_fetch:
                with (opener or httpx.Client)(timeout=config["timeout_seconds"],follow_redirects=False,trust_env=False) as client:
                    for kind in selected:
                        for day in planned(kind,manifest,journal,config,now):
                            result=collect(client,kind,day,RAW,config)
                            new.append(result)
                            status(last_source=kind,last_observation_examined=day)
            journal+=new
            atomic(JOURNAL,journal)
            import pandas as pd
            pd.DataFrame(journal).to_csv(REPORT/"publication_calendar.csv",index=False)
            sources={}
            for key in ("hal","fx"):
                entries=[e for e in journal if e["source"]==key]
                last=max(entries,key=lambda e:(e["observation_date"],e["retrieved_at"]),default={})
                good=max((e for e in entries if e["status"]=="OBSERVED_DATA"),key=lambda e:e["observation_date"],default={})
                latest_by_day={e["observation_date"]:e for e in entries}
                sources[key]={"latest_observation_date_checked":last.get("observation_date"),
                              "latest_status":last.get("status","NOT_CHECKED"),
                              "last_successful_access":max((e["retrieved_at"] for e in entries if e.get("http")==200),default=None),
                              "last_observed_date":good.get("observation_date"),
                              "unresolved":[d for d,e in latest_by_day.items() if e["status"] in ("FETCH_FAILED","PARTIAL_RESPONSE","UNKNOWN_PUBLICATION")]}
            status(stage="COLLECTED",sources=sources,samples=new)
            if mode=="update":
                status(stage="BUILDING_CANDIDATE")
                folder,diagnostics=build(ROOT,POINTER,journal,RAW,now)
                state["merge"]=diagnostics
                if folder is not None:
                    result=validate_and_promote(ROOT,folder,POINTER,status,activate=True)
                    status(stage="ACTIVATED",active_snapshot_id=result["snapshot_id"],forecast_coverage=result["counts"],
                           last_successful_update=clock().isoformat(),cache_sha256=result["cache_sha256"])
                else:
                    status(stage="NO_CHANGE")
            status(elapsed_seconds=perf_counter()-started)
            atomic(REPORT/"update_pipeline_results.json",state)
            return state
        except Exception as exc:
            status(stage="FAILED",last_update_error_code=type(exc).__name__,elapsed_seconds=perf_counter()-started)
            atomic(REPORT/"update_pipeline_results.json",state)
            raise


def scheduler(config,*,interval=5,max_ticks=None,action=None,now=clock,pause=sleep):
    last=None
    ticks=0
    while max_ticks is None or ticks<max_ticks:
        current=now()
        key=current.strftime("%Y-%m-%d %H:%M")
        minute=key.split()[1]
        if key!=last and minute in config["schedule"]:
            last=key
            try:
                (action or run)(config["schedule"][minute],config)
            except Exception as error:
                print(type(error).__name__,flush=True)
        ticks+=1
        if max_ticks is None or ticks<max_ticks:
            pause(interval)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["hal","fx","collect","update","status","schedule"])
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--offline",action="store_true",help="İndirilmiş kanıtları işle, ağa çıkma")
    args=parser.parse_args()
    config=read(CONFIG)
    if args.mode=="status":
        print(STATUS.read_text(encoding="utf8") if STATUS.exists() else "Henüz çalıştırılmadı")
    elif args.mode=="schedule":
        if args.dry_run:
            print(json.dumps(config["schedule"]))
            return
        with lock(ROOT/"logs/automation/scheduler.lock"):
            try:
                scheduler(config)
            except KeyboardInterrupt:
                pass
    else:
        result=run(args.mode,config,dry=args.dry_run,no_fetch=args.offline)
        print(json.dumps({k:v for k,v in result.items() if k not in ("samples","merge")},ensure_ascii=False,default=str))


if __name__=="__main__":
    main()
