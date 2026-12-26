"""Run V3 archive-only ensembles and sequential E0 development stages."""
import argparse
from datetime import datetime,timezone
import gc
import json
from time import monotonic

import numpy as np
import pandas as pd

from common.training.artifacts import digest, write_json
from common.training.checkpoints import atomic_json, serial_lock
from common.utils.training_resources import snapshot
import run as r
import study as s


def label_date(fold):
    return fold.cutoff


def leaves(node):
    if node["kind"]=="model":
        return {node["label"]}
    if node["kind"]=="baseline":
        return set()
    a,b=("left","right") if node["kind"]=="blend" else ("primary","backup")
    return leaves(node[a])|leaves(node[b])


def display_rules(rules):
    return {name:value for name,value in rules.items() if name!=value.get("label") or value["kind"]!="model"}


def prior_ranks(task, ensembles):
    rules={name:s.rep(name) for name in task.cv}
    for name in ("Naive","Seasonal Naive"):
        rules[name]=s.base(name)
    for name,node in ensembles.items():
        rules[name]=node
    return rules


def report_archive(task):
    archive=r.CONFIG/f"{task.tag}_ensemble.json"
    if archive.is_file():
        return r.read(archive)
    results=s.archive_ensemble(task)
    frozen={name:node for name,(node,_) in results.items()}
    atomic_json(archive,frozen)
    return frozen


def before_after(task,rule,anchor,frames):
    active=s.from_rule(rule,anchor,frames)
    fallback=active.where(np.isfinite(active),anchor.prediction)
    return r.score(anchor.assign(prediction=active),task.res),r.score(anchor.assign(prediction=fallback),task.res),int(active.isna().sum())


def validation_candidates(task, rules, deadline):
    new=[name for name in task.cv if name.startswith("V3.")]
    ordered,scores=s.comparable_ranking(task,list(task.cv),task.cv,task.v1)
    # A finalist must be competitive with accessible prior predictions, with a
    # chronological transparent fallback when primary coverage is incomplete.
    order=[name for name in ordered if name in new]
    evaluated=[]
    for name in order:
        if len(evaluated)==2:
            break
        try:
            vals=s.experiment(task,name,task.spec[name],task.validation,"validation")[0]
            task.val[name]=r.rowset(vals,task.selection)
            evaluated.append(name)
        except (RuntimeError,ValueError,MemoryError,ArithmeticError) as e:
            r.log(f"{task.tag} doğrulama sorunu {name}: {e}")
    descriptions=[]
    for name,rule in rules.items():
        if leaves(rule)<=set(task.val):
            descriptions.append((name,rule))
        elif rule["kind"]=="blend":
            s.CLAIMED.append(dict(tag=task.tag,label=name,stage="validation",status="skipped-no-archive",
                                  error="Bileşen ana doğrulama tahmini bulunmuyor"))
    for name in task.val:
        if name not in rules:
            descriptions.append((name,s.rep(name)))
    benchmark=task.val[task.v1]
    ranked=[]
    rows=[]
    for name,node in descriptions:
        cv_anchor=task.cv[task.v1]
        cv_primary,cv_system,_=before_after(task,node,cv_anchor,task.cv)
        primary,system,missing=before_after(task,node,benchmark,task.val)
        p=s.from_rule(node,benchmark,task.val)
        a,b=r.common(benchmark.assign(prediction=p),benchmark)
        paired=r.score(a,task.res)
        old=r.score(b,task.res)
        has_ref=any(task.spec[n]["reference"] for n in leaves(node))
        safe_rule=s.fallback(node,task.v1) if missing or has_ref or node["kind"] in {"baseline","blend"} else node
        val_fallback=p.where(np.isfinite(p),benchmark.prediction)
        base_scores={}
        columns=list(r.CHANNEL.values())
        for baseline,column in r.CHANNEL.items():
            sub=benchmark.loc[np.isfinite(benchmark[column])]
            model=r.score(sub.assign(prediction=val_fallback.loc[sub.index]),task.res)["primary"]
            reference=r.score(sub,task.res,column)["primary"]
            base_scores[baseline]=model-reference
        record=dict(task=task.tag,candidate=name,system=safe_rule["label"],primary_n=primary["n"],
                    fallback_n=system["n"],missing_ref_or_component=missing,cv_primary=cv_primary["primary"],
                    cv_system=cv_system["primary"],cv_std=cv_system["std"],validation_primary=primary["primary"],
                    validation_system=system["primary"],validation_common_primary=paired["primary"],
                    validation_v1_common=old["primary"],mae=system["mae"],rmse=system["rmse"],r2=system["r2"],
                    macro_mae=system["macro_mae"],naive_delta=base_scores["Naive"],seasonal_delta=base_scores["Seasonal Naive"],
                    model_count=len(leaves(safe_rule)))
        rows.append(record)
        ranked.append((record,safe_rule,val_fallback))
    best=min(t[0]["validation_system"] for t in ranked)
    close=[t for t in ranked if t[0]["validation_system"]<=best*1.01]
    close.sort(key=lambda t:(sum(t[0][name]>0 for name in ("naive_delta","seasonal_delta")),
                              -t[0]["primary_n"],t[0]["cv_std"],t[0]["model_count"],t[0]["validation_system"]))
    meta,rule,series=close[0]
    incumbent=min((t for t in ranked if t[0]["candidate"] in {task.v1,task.v2}),
                  key=lambda t:t[0]["validation_system"])
    if meta["validation_system"]>incumbent[0]["validation_system"] and meta["candidate"] not in {task.v1,task.v2}:
        meta,rule,series=incumbent
    r.csv(f"{task.tag}_validation",rows)
    chosen_specs={name:task.spec[name] for name in sorted(leaves(rule))}
    fixed={}
    for name,spec in chosen_specs.items():
        counts=[m["early_stopping"].get("iterations") for m in task.legacy_meta[name]]
        counts=[x for x in counts if x]
        fixed[name]=spec["fixed"] or (int(np.median(counts)) if counts else None)
    frozen=dict(tag=task.tag,resolution=task.res,target=task.target,rule=rule,specs=chosen_specs,
                fixed_iterations=fixed,cutoff=task.selection,chosen=meta,scope="E0",
                correction_policy=cli_policy(task),source_hash=task.group["dataset_sha256"],
                development_reference={"v1":task.v1,"v2":task.v2},feature_order=list(task.schema.features))
    return frozen,benchmark.assign(prediction=series)


def cli_policy(task):
    return r.cli.read_frozen(r.V1,task.item)["correction_policy"]


def development(task, deadline):
    ensemble=report_archive(task)
    if task.res!="monthly":
        for algorithm in ("lightgbm","catboost"):
            spec=r.fit_profile(task.item,algorithm,"log",task.base if task.res=="daily" else "_weekly_reference")
            try:
                s.experiment(task,f"V3-pilot-{algorithm}",spec,task.folds[0],"pilot")
            except (RuntimeError,ValueError,MemoryError,ArithmeticError) as e:
                r.log(f"{task.tag} {algorithm} pilot: {e}")
    s.variants(task,deadline)
    s.features(task,deadline)
    s.tune(task,deadline)
    rules=prior_ranks(task,ensemble)
    anchor=task.cv[task.v1]
    cv_rows=[]
    for name,frame in task.cv.items():
        old,model=s.same_score(task,anchor,frame)
        detail=r.score(frame,task.res)
        cv_rows.append(dict(task=task.tag,candidate=name,coverage=detail["n"]/len(anchor),
                            reference_missing=len(anchor)-detail["n"],paired_v1=old["primary"],paired_model=model["primary"],
                            own=detail["primary"],mae=detail["mae"],rmse=detail["rmse"],r2=detail["r2"],std=detail["std"],
                            macro_mae=detail["macro_mae"],n=detail["n"],folds=json.dumps(detail["folds"])))
    r.csv(f"{task.tag}_cv",cv_rows)
    r.csv(f"{task.tag}_incremental",task.curves)
    out, validation=validation_candidates(task,rules,deadline)
    frozen=r.CONFIG/f"{task.tag}.json"
    if frozen.is_file():
        assert r.read(frozen)==out
    else:
        atomic_json(frozen,out)
    validation.reset_index().to_csv(r.REPORT/f"{task.tag}_final_validation_predictions.csv",index=False)
    r.log(f"{task.tag} seçim sabitlendi: {out['chosen']['system']} ({out['chosen']['validation_system']:.3f})")


def process(mode):
    for folder in (r.OUTPUT,r.CONFIG,r.RESULT,r.REPORT,r.MODELS):
        folder.mkdir(parents=True,exist_ok=True)
    with serial_lock(r.OUTPUT):
        elapsed=monotonic()
        start=r.CONFIG/"started.json"
        if not start.exists():
            atomic_json(start,{"started":datetime.now(timezone.utc).isoformat()})
        protected=r.verify_protected()
        r.log(f"{protected} kaynak bütünlüğü doğrulandı")
        r.e3_audit()
        write_json(r.CONFIG/"resources.json",r.resources(str(r.OUTPUT))|snapshot(r.OUTPUT,gpu=True))
        items=r.read(r.INPUT/"adapter/final_manifest.json")["tasks"]
        reuse=[]
        for item in items:
            task=r.Task(item)
            r.log(f"V3.1 {task.tag} arşiv")
            task.archives()
            report_archive(task)
            reuse.extend(dict(task=task.tag,candidate=a,stage=b,fold=c,status="reused") for a,b,c in task.reused)
            del task
            gc.collect()
        r.csv("yeniden_kullanilan_foldlar",reuse)
        if mode=="archive":
            return
        if (r.CONFIG/"freeze_sha256.json").exists():
            r.log("Mevcut seçimler dondurulmuş; geliştirme yeniden çalıştırılmadı.")
            return
        for item in items:
            task=r.Task(item)
            if (r.CONFIG/f"{task.tag}.json").exists():
                r.log(f"{task.tag}: önceden sabitlenmiş")
                continue
            task.archives()
            task.load()
            rolling_cap=monotonic()+(22*60 if task.res!="monthly" else 18*60)
            deadline=min(rolling_cap,elapsed+135*60)
            development(task,deadline)
            r.csv("calisma",s.CLAIMED)
            del task
            gc.collect()
        r.log("ALTI GELİŞTİRME KARARI TAMAMLANDI")


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--stage",choices=("archive","develop"),default="develop")
    process(args.parse_args().stage)
