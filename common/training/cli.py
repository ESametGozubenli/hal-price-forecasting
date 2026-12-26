"""Stage 6.2 CLI. Read-only planning is the default; real execution stays gated."""
import argparse
from datetime import datetime,timezone
from copy import copy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from common.data.regression_acceptance import guard_training_request,require_scoped_approval
from common.data.audit_delivery import audit_delivery
from common.data.dataset import DatasetSchema,load_dataset,select_features
from common.splitting.temporal import day
from common.training.artifacts import digest
from common.training.checkpoints import Journal,atomic_json,identity,progress,serial_lock
from common.training.hyperparameters import profiles,settings
from common.training.model_registry import REGISTRY
from common.training.selection import common_scope,rank_candidates
from common.training.training_runner import _approve,_config,_folds,refit_application,run_training
from common.utils.training_resources import check_budget,snapshot

TASK_ORDER=[(r,t,h) for t in ("regression","classification") for r in ("daily","weekly","monthly")
            for h in (("minimum","maximum") if t=="regression" else ("direction",))]
FAST_ORDER=("lightgbm","xgboost","catboost","linear","logistic")

STAGES=("pilot","e0","external","tune","thresholds","validation","test","deployment","all")


def tag(item):
    return (item["resolution"],item["task"],item["target_type"])


def label(group,algorithm,variant=0,threshold=None):
    return "|".join([group,algorithm,str(variant),str(threshold or "main")])


def task_records(manifest,args):
    items=manifest["tasks"]
    if len({tag(item) for item in items})!=len(items) or any(tag(item) not in TASK_ORDER for item in items):
        raise ValueError("Görev manifestinde geçersiz ya da yinelenen görev")
    result=sorted((item for item in items if not args.task or item["task"]==args.task),key=lambda x:TASK_ORDER.index(tag(x)))
    if args.resolution:
        result=[item for item in result if item["resolution"]==args.resolution]
    if args.target:
        result=[item for item in result if item["target_type"]==args.target]
    if not result:
        raise ValueError("Seçilen görev manifestte yok")
    return result


def admission(task,explicit,scope=None,stage=None):
    if scope:
        require_scoped_approval(scope,task,stage,explicit)
        return
    state=_config("training_config")
    permission=state["task_permissions"][task]
    if not (explicit and state["real_training"]["real_training_enabled"] is True
            and all(state["real_training"][key] is True for key in ("data_delivery_verified","strategy_approved"))
            and permission.get("training_enabled") is True and permission.get("data_delivery_verified") is True):
        raise PermissionError("Gerçek eğitim kilitli veya görev onayı eksik")


def config_for(item,group,algorithm,stage,explicit,variant=0,alternative=None):
    bases=item["groups"] if alternative is None else item.get("alternatives",{}).get(str(alternative),{})
    if group not in bases:
        raise ValueError(f"Doğrulanabilir manifest grubu yok: {group}")
    configured=bases[group]
    override=item.get("resource_overrides",{}).get(algorithm,{})
    profile=settings(item["task"],algorithm,device=override.get("device",item.get("devices",{}).get(algorithm)),
                     pilot=stage=="pilot",variant=variant)
    if override or item.get("devices",{}).get(algorithm):
        reason=override.get("reason") or item.get("device_adjustment_reasons",{}).get(algorithm)
        if not isinstance(reason,str) or not reason.strip():
            raise ValueError("Cihaz veya iş parçacığı uyarlamasının gerekçesi gerekli")
        jobs=override.get("n_jobs",profile["n_jobs"])
        if type(jobs) is not int or not 1<=jobs<=profile["n_jobs"]:
            raise ValueError("İşçi sayısı başlangıç bütçesini aşamaz")
        profile.update(n_jobs=jobs,resource_adjustment_reason=reason)
    evaluation={"validation":"validation","test":"final_test"}.get(stage,"cv")
    policy=_config(f"{item['resolution']}_config")
    threshold=(alternative or policy["classification"]["threshold"]) if item["task"]=="classification" else None
    threshold_key=configured.get("label_threshold")
    if threshold is not None and str(threshold_key)!=str(threshold):
        raise ValueError("Etiket sütunu ve eşik teslim manifestinde eşleşmeli")
    if configured.get("numeric_float32") is True:
        profile["preprocessing"]={**profile["preprocessing"],"numeric_float32":True}
    if item.get("accelerated") and algorithm in {"xgboost","lightgbm","catboost"}:
        count="iterations" if algorithm=="catboost" else "n_estimators"
        profile["model_params"]={**profile["model_params"],count:300}
        profile["parameter_version"]="6.2.0-urgent-300"
        profile["early_stopping_fallback"]=300
    request={**configured,**profile,"mode":"real","algorithm":algorithm,"target_type":item["target_type"],
             "experiment_group":group,"evaluation":evaluation,"user_started_real_training":explicit,
             "threshold":threshold,"early_stopping":stage not in {"test","deployment"},
             "observation_rule":policy["tasks"][item["task"]]["eligibility"]}
    request["development_selection_cutoff"]=item.get("cv_selection_cutoff")
    if stage=="pilot":
        request["pilot_row_limit"]=item.get("pilot_row_limit")
    guard_training_request(request)
    sc=DatasetSchema(**request["schema"])
    if (sc.resolution,sc.task)!=(item["resolution"],item["task"]):
        raise ValueError("Manifest ve veri çözünürlüğü/görevi farklı")
    if not configured.get("data_version"):
        raise ValueError("Veri sürümü gerekli")
    if item["task"]=="regression" and not {"baseline_column","seasonal_baseline_column"}<=configured.keys():
        raise ValueError("İki denetlenmiş regresyon baseline sütunu gerekli")
    return request


def result_files(root,item,stages):
    result={}
    for file in Path(root).glob("*/status.json"):
        state=json.loads(file.read_text(encoding="utf-8"))
        key=state["identity"]
        if key.get("stage") not in stages or (key["resolution"],key["task"],key["target_type"])!=tag(item):
            continue
        request_bases=item.get("groups",{}) if key.get("alternative") is None else item.get("alternatives",{}).get(str(key["alternative"]),{})
        config=request_bases.get(key["experiment_group"],{})
        if (not config or key.get("data_version")!=config.get("data_version")
                or key.get("data_hash")!=config.get("dataset_sha256")
                or key.get("parameter_version") not in {profiles()["version"],"6.2.0-urgent-300"}):
            continue
        if item.get("accelerated") and key["algorithm"] not in FAST_ORDER:
            continue
        current=config_for(item,key["experiment_group"],key["algorithm"],key["stage"],True,
                           key["variant"],key.get("alternative"))
        normalized=json.loads(json.dumps({k:v for k,v in current.items()
                               if k not in {"data_path","output_dir","user_started_real_training","approval_scope","execution_stage"}},default=str))
        if key["settings"]!=normalized:
            continue
        directory=Journal(root,key).completed()
        if directory is None:
            continue
        name=key["candidate"]
        meta=json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
        sc=meta["schema"]
        table=pd.read_csv(directory/"predictions.csv",dtype={sc["series"]:"string"})
        table=table.rename(columns={k:v for k,v in ((sc["series"],"series_id"),(sc["origin"],"forecast_origin"),
                        (sc["horizon"],"horizon")) if k and k!=v})
        result.setdefault(name,[]).append((key,meta,table))
    return result


def scores_for(entries,item,cutoff,*,require_folds=False):
    if require_folds:
        expected={value["name"] for value in _config(f"{item['resolution']}_config")["date_policy"]["folds"]}
        entries={name:rows for name,rows in entries.items()
                 if {row[0]["fold"] for row in rows}==expected and len(rows)==len(expected)}
    elif any(len(rows)!=1 for rows in entries.values()):
        raise ValueError("Doğrulama için aday başına tek güncel deney gerekli")
    frames={name:pd.concat([row[2] for row in rows],ignore_index=True) for name,rows in entries.items()}
    scores,scopes=common_scope(frames,item["task"],item["resolution"],cutoff,return_scopes=True)
    for name,score in scores.items():
        if require_folds and score["folds_scored"]!=len(expected):
            raise ValueError("Ortak seçim kapsamında her fold için geçerli skor gerekli")
        metadata=[row[1] for row in entries[name]]
        score["seconds_fit"]=sum(meta["seconds_fit"] for meta in metadata)
        score["resources"]=max(meta["peak_resources"]["peak_rss_bytes"] for meta in metadata)
        score["external"]=entries[name][0][0]["experiment_group"]!="E0"
    return scores,entries,scopes


def planned(item,stage,root,args):
    allowed=REGISTRY[item["task"]]
    if stage in {"pilot","e0"}:
        options=[("E0",name,0,None) for name in allowed if not item.get("accelerated") or name in FAST_ORDER]
    elif stage in {"external","tune","thresholds","validation"}:
        previous=result_files(root,item,{"e0"} if stage=="external" else {"e0","external","tune"})
        if stage=="tune":
            previous={name:rows for name,rows in previous.items() if rows[0][0]["variant"]==0}
        scores,records,_=scores_for(previous,item,item["cv_selection_cutoff"],require_folds=True)
        order=rank_candidates(scores,item["task"],resource_tiebreak=stage not in {"external","validation"})
        leading=[records[name][0][0] for name in order]
        if stage=="external":
            groups=_config(f"{item['resolution']}_config")["tasks"][item["task"]]["external_experiments"]
            options=[(group,key["algorithm"],0,None) for key in leading[:2] for group in ("E1","E2","E3")
                     if group in item["groups"] and groups[group]["status"]=="eligible"]
        elif stage=="tune":
            key=leading[0]
            options=[(key["experiment_group"],key["algorithm"],v,None) for v in
                     range(1,len(profiles()["models"][key["algorithm"]]["tuning"])+1)]
        elif stage=="thresholds":
            key=leading[0]
            if item["task"]!="classification":
                options=[]
            else:
                values=_config(f"{item['resolution']}_config")["classification"]["alternatives"]
                options=[(key["experiment_group"],key["algorithm"],key["variant"],v)
                         for v in values if key["experiment_group"] in item.get("alternatives",{}).get(v,{})]
        else:
            # One best configuration per algorithm, up to two finalists.
            finalists={}
            for key in leading:
                finalists.setdefault(key["algorithm"],key)
            options=[(key["experiment_group"],key["algorithm"],key["variant"],None) for key in list(finalists.values())[:2]]
    else:
        frozen=read_frozen(root,item)
        options=[(frozen["group"],frozen["algorithm"],frozen["variant"],None)]
    if args.algorithm:
        if args.algorithm not in allowed:
            raise ValueError("Görev için geçersiz algoritma")
        options=[option for option in options if option[1]==args.algorithm]
    if args.group:
        if args.group not in {"E0","E1","E2","E3"}:
            raise ValueError("Kapalı veya eşdeğer deney grubu")
        options=[option for option in options if option[0]==args.group]
    return options


def frozen_path(root,item):
    return Path(root)/("selection-"+"-".join(tag(item))+".json")


def read_frozen(root,item):
    path=frozen_path(root,item)
    if not path.is_file():
        raise PermissionError("Dondurulmuş nihai seçim gerekli")
    frozen=json.loads(path.read_text(encoding="utf-8"))
    if frozen["task_tag"]!=list(tag(item)):
        raise ValueError("Dondurulmuş seçim görevle uyuşmuyor")
    return frozen


def freeze(root,item,explicit,scope=None):
    admission(item["task"],explicit,scope,"selection")
    cutoff=item["test_selection_cutoff"]
    cv=result_files(root,item,{"e0","external","tune"})
    validation=result_files(root,item,{"validation"})
    scores,entries,scopes=scores_for(validation,item,cutoff)
    cv_scores,_,_=scores_for({name:cv[name] for name in scores if name in cv},item,item["cv_selection_cutoff"],require_folds=True)
    for name in scores:
        scores[name]["validation_std"]=scores[name]["std"]
        scores[name]["std"]=cv_scores[name]["std"]
    winner=rank_candidates(scores,item["task"])[0]
    key,meta,_=entries[winner][0]
    current=item["groups"][key["experiment_group"]]
    counts=[row[1]["early_stopping"].get("iterations") for row in cv[winner]]
    counts=[n for n in counts if n and n>0]
    record=dict(task_tag=list(tag(item)),candidate=winner,algorithm=key["algorithm"],variant=key["variant"],
                group=key["experiment_group"],version=key["parameter_version"],data_hash=current["dataset_sha256"],
                feature_order=meta["feature_order"],device=key["device"],model_params=key["profile_params"],n_jobs=key["settings"]["n_jobs"],
                threshold=key["threshold"],max_available_at=scores[winner]["max_available_at"],
                validation_cutoff=cutoff,cv_cutoff=item["cv_selection_cutoff"],
                fixed_iterations=int(pd.Series(counts).median()) if counts else None,
                correction_policy=item.get("approved_correction_policy","raw"),reason="Ana doğrulama ve yakın adaylarda CV kararlılığı, kaynak ve dış veri kullanımı",
                scores=scores,cv_scores=cv_scores)
    if record["correction_policy"] not in {"raw","clip_and_order"}:
        raise ValueError("Geçersiz sabit düzeltme politikası")
    path=frozen_path(root,item)
    if path.exists():
        raise FileExistsError("Nihai seçim zaten dondurulmuş")
    if item["resolution"]=="monthly" and item["task"]=="regression":
        from common.evaluation.uncertainty import calibrate_monthly
        calibration=calibrate_monthly(scopes[winner].assign(partition="validation",out_of_sample=True),
                                      min_samples=profiles()["intervals"]["monthly_min_calibration_rows"],cutoff=cutoff)
        target=path.with_suffix(".calibration.csv")
        calibration.to_csv(target,index=False,encoding="utf-8-sig")
        record["calibration_sha256"]=digest(target)
    normalized=json.loads(pd.Series([record]).to_json(orient="values"))[0]
    atomic_json(path,normalized)
    rows=[dict(candidate=name,validation_primary=result["primary"],cv_primary=cv_scores[name]["primary"],
               cv_std=cv_scores[name]["std"],evaluation_rows=result["n"],selected=name==winner)
          for name,result in scores.items()]
    pd.DataFrame(rows).to_csv(path.with_suffix(".summary.csv"),index=False,encoding="utf-8-sig")
    return path


def execute(manifest,args):
    items=task_records(manifest,args)
    if args.stage=="all":
        if args.algorithm or args.group or args.fold:
            raise ValueError("Tam akış, algoritma, grup ve fold filtreleriyle kullanılamaz")
        for stage in ("pilot","e0","external","tune","thresholds","validation"):
            options=copy(args)
            options.stage=stage
            execute(manifest,options)
        return
    if not args.execute:
        for item in items:
            if args.group and args.group not in {"E0","E1","E2","E3"}:
                raise ValueError("Kapalı veya eşdeğer deney grubu")
            names=[name for name in REGISTRY[item["task"]] if not item.get("accelerated") or name in FAST_ORDER]
            if args.algorithm:
                if args.algorithm not in names:
                    raise ValueError("Görev için geçersiz algoritma")
                names=[args.algorithm]
            folds=[entry["name"] for entry in _config(f"{item['resolution']}_config")["date_policy"]["folds"]]
            if args.fold:
                if args.fold not in folds:
                    raise ValueError("Bilinmeyen fold")
                folds=[args.fold]
            print(json.dumps(dict(task=tag(item),stage=args.stage,algorithms=names,folds=folds,
                                  planned_fits=len(names)*len(folds) if args.stage in {"e0","pilot"} else None,
                                  configured_groups=list(item.get("groups",{}))),ensure_ascii=False))
        return
    for item in items:
        admission(item["task"],args.approve_real,args.approval_scope,args.stage)
    root=Path(args.output).resolve()
    if args.stage in {"test","deployment"} and args.fold:
        raise ValueError("Nihai test veya uygulama için tek CV fold seçilemez")
    started=datetime.now(timezone.utc)
    with serial_lock(root):
        if args.stage=="deployment":
            for item in items:
                frozen=read_frozen(root,item)
                request=config_for(item,frozen["group"],frozen["algorithm"],"deployment",True,frozen["variant"])
                bind_frozen(request,item,frozen,root)
                if args.approval_scope:
                    request.update(approval_scope=args.approval_scope,execution_stage="deployment")
                deployment=item["deployment"]
                required={"model_fit_cutoff","forecast_origin","last_known_source_date"}
                if set(deployment)!=required:
                    raise ValueError("Uygulama refit yalnız kesim, başlangıç ve kaynak tarihini alır")
                request.update(deployment,manual_refit_requested=True,output_dir=str(root),
                               evaluation="final_test")
                print(refit_application(request))
            return
        # Build fold jobs first so progress records the actual requested count.
        jobs=[]
        for item in items:
            for group,algorithm,variant,alternative in planned(item,args.stage,root,args):
                request=config_for(item,group,algorithm,args.stage,True,variant,alternative)
                if args.approval_scope:
                    request.update(approval_scope=args.approval_scope,execution_stage=args.stage)
                if args.stage=="test":
                    bind_frozen(request,item,read_frozen(root,item),root)
                schema=DatasetSchema(**request["schema"])
                resolution,_=_approve(request,schema)
                folds=_folds(request,resolution)
                if args.fold:
                    folds=[fold for fold in folds if fold.name==args.fold]
                    if not folds:
                        raise ValueError("İstenen fold bu çalışmada yok")
                source_hash=digest(request["data_path"])
                if source_hash!=request["dataset_sha256"]:
                    raise ValueError("Manifest ile veri hash’i uyuşmuyor")
                for fold in folds:
                    key=dict(stage=args.stage,task=schema.task,resolution=schema.resolution,target_type=item["target_type"],
                             algorithm=algorithm,experiment_group=group,fold=fold.name,fold_dates=vars(fold),
                             candidate=label(group,algorithm,variant,alternative),variant=variant,alternative=alternative,
                             threshold=request["threshold"],data_hash=source_hash,data_version=request["data_version"],
                             parameter_version=request["parameter_version"],profile_params=request["model_params"],
                             device=request["device"],settings={k:v for k,v in request.items()
                                                                 if k not in {"data_path","output_dir","user_started_real_training","approval_scope","execution_stage"}})
                    jobs.append((key,dict(request,fold_name=fold.name)))
        if args.stage=="e0" and any(item.get("accelerated") for item in items):
            if not all(item.get("accelerated") for item in items):
                raise ValueError("Eski ve hızlandırılmış sıra aynı koşuda kullanılamaz")
            jobs.sort(key=lambda job:FAST_ORDER.index(job[0]["algorithm"]))
        selected={identity(key) for key,_ in jobs}
        reused=0
        for key,request in jobs:
            journal=Journal(root,key)
            if journal.completed() is not None:
                reused+=1
                continue
            current={k:key[k] for k in ("resolution","task","target_type","algorithm","fold")}
            try:
                check_budget(snapshot(root,gpu=request["device"]!="cpu"),profiles()["resources"],request["device"])
            except RuntimeError as exc:
                journal.write("SKIPPED",error=str(exc))
                progress(root,planned=len(jobs),started=started,current=current,session_skipped=reused,selected=selected)
                continue
            attempt=journal.start()
            progress(root,planned=len(jobs),started=started,current=current,session_skipped=reused,selected=selected)
            try:
                with TemporaryDirectory(dir=journal.folder,prefix="work-") as work:
                    outcome=run_training(dict(request,output_dir=work))
                    source=Path(outcome["output"])/"fold_1"
                    attempt.mkdir()
                    if args.stage=="test":
                        selected_path=Path(request["selection_path"])
                        shutil.copy2(selected_path,attempt/"selection.json")
                        frozen=read_frozen(root,next(item for item in items if tag(item)==(key["resolution"],key["task"],key["target_type"])))
                        calibration=selected_path.with_suffix(".calibration.csv")
                        if frozen.get("calibration_sha256"):
                            if digest(calibration)!=frozen["calibration_sha256"]:
                                raise ValueError("Dondurulmuş kalibrasyon özeti uyuşmuyor")
                            shutil.copy2(calibration,attempt/"calibration.csv")
                            from common.evaluation.uncertainty import apply_monthly_intervals,interval_metrics
                            h=DatasetSchema(**request["schema"]).horizon
                            pred=pd.read_csv(source/"predictions.csv").rename(columns={h:"horizon"})
                            intervals=apply_monthly_intervals(pred,pd.read_csv(calibration))
                            intervals.to_csv(attempt/"prediction_intervals.csv",index=False,encoding="utf-8-sig")
                            measures={}
                            for horizon,part in intervals.groupby("horizon"):
                                measure=interval_metrics(part.actual,part.lower,part.upper)
                                measures[str(horizon)]={k:(v if pd.notna(v) else None) for k,v in measure.items()}
                            measure=interval_metrics(intervals.actual,intervals.lower,intervals.upper)
                            measures["overall"]={k:(v if pd.notna(v) else None) for k,v in measure.items()}
                            atomic_json(attempt/"interval_metrics.json",measures)
                    for f in source.iterdir():
                        if f.suffix in {".csv",".json"} or args.stage=="test":
                            shutil.move(f,attempt/f.name)
                    atomic_json(attempt/"fold_result.json",{"run_id":outcome["run_id"],"verified":outcome["artifacts_verified"]})
                    journal.complete(attempt)
            except Exception as exc:
                journal.write("FAILED",attempt=attempt.name,error=str(exc))
            progress(root,planned=len(jobs),started=started,current=current,session_skipped=reused,selected=selected)
        summary=progress(root,planned=len(jobs),started=started,session_skipped=reused,selected=selected)
        if summary["FAILED"]:
            raise RuntimeError("Bir veya daha fazla fold başarısız. failed_runs.json dosyasını incele.")


def bind_frozen(request,item,frozen,root):
    path=frozen_path(root,item)
    if (frozen["data_hash"]!=request["dataset_sha256"] or frozen["version"]!=request["parameter_version"]
            or frozen["device"]!=request["device"] or frozen["threshold"]!=request["threshold"]
            or frozen["n_jobs"]!=request["n_jobs"]
            or frozen["model_params"]!=request["model_params"]
            or frozen["feature_order"]!=list(DatasetSchema(**request["schema"]).features)):
        raise PermissionError("Dondurulmuş seçim ile test yapılandırması uyuşmuyor")
    request.update(selection_frozen=True,selection_path=str(path),selection_sha256=digest(path),
                   fixed_iterations=frozen["fixed_iterations"])


def verify_model(root,experiment_id,data_path,publish_to=None):
    if len(experiment_id)!=64 or any(ch not in "0123456789abcdef" for ch in experiment_id):
        raise ValueError("Geçersiz deney kimliği")
    status=json.loads((Path(root)/experiment_id/"status.json").read_text(encoding="utf-8"))
    journal=Journal(root,status["identity"])
    if journal.key!=experiment_id:
        raise ValueError("Deney kimliği kayıtla uyuşmuyor")
    folder=journal.completed()
    if folder is None or not (folder/"pipeline.joblib").is_file():
        raise ValueError("Doğrulanmış nihai Pipeline bulunamadı")
    meta=json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
    if digest(data_path)!=meta["source_sha256"]:
        raise ValueError("Doğrulama veri hash’i modelle uyuşmuyor")
    schema=DatasetSchema(**meta["schema"])
    data=load_dataset(data_path,schema)
    saved=pd.read_csv(folder/"predictions.csv",dtype={schema.series:"string"})
    saved[schema.origin]=pd.to_datetime(saved[schema.origin])
    matched=saved[list(schema.primary_key)].merge(data,on=list(schema.primary_key),how="left",validate="one_to_one",indicator=True)
    if not matched._merge.eq("both").all():
        raise ValueError("Kaydedilen tahmin anahtarları veriyle uyuşmuyor")
    model=joblib.load(folder/"pipeline.joblib")
    np.testing.assert_allclose(model.predict(select_features(matched,schema)),saved.prediction,rtol=1e-6,atol=1e-8)
    artifact=folder/"pipeline.joblib"
    if publish_to is not None:
        if status["identity"].get("stage")!="test":
            raise ValueError("Yalnız tarihsel kronolojik testte doğrulanmış nihai Pipeline yayınlanabilir")
        destination=Path(publish_to).resolve()/experiment_id
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=destination.parent,prefix="publish-") as working:
            staged=Path(working)/"model"
            staged.mkdir()
            for name,checksum in status["files"].items():
                if name in {"predictions.csv","prediction_intervals.csv"}:
                    continue
                shutil.copy2(folder/name,staged/name)
                if digest(staged/name)!=checksum:
                    raise ValueError("Model paketi kopyası uyuşmuyor")
            staged.rename(destination)
        artifact=destination/"pipeline.joblib"
    return {"experiment_id":experiment_id,"predictions_verified":len(saved),"artifact":str(artifact)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    audit=sub.add_parser("audit")
    audit.add_argument("data",type=Path)
    audit.add_argument("manifest",type=Path)
    verify=sub.add_parser("verify")
    verify.add_argument("experiment_id")
    verify.add_argument("data",type=Path)
    verify.add_argument("--output",required=True)
    verify.add_argument("--publish-to",type=Path)
    for name in ("run","select"):
        cmd=sub.add_parser(name)
        cmd.add_argument("manifest",type=Path)
        cmd.add_argument("--output",required=True)
        cmd.add_argument("--task",choices=REGISTRY)
        cmd.add_argument("--resolution",choices=("daily","weekly","monthly"))
        cmd.add_argument("--target",choices=("minimum","maximum","direction"))
        cmd.add_argument("--approve-real",action="store_true")
        cmd.add_argument("--approval-scope")
        if name=="run":
            cmd.add_argument("--stage",choices=STAGES,required=True)
            cmd.add_argument("--algorithm")
            cmd.add_argument("--group")
            cmd.add_argument("--fold")
            cmd.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    if args.command=="verify":
        print(json.dumps(verify_model(args.output,args.experiment_id,args.data,args.publish_to),ensure_ascii=False,indent=2))
        return
    manifest=json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if args.command=="audit":
        print(json.dumps(audit_delivery(args.data,manifest),ensure_ascii=False,indent=2))
    elif args.command=="select":
        items=task_records(manifest,args)
        for item in items:
            admission(item["task"],args.approve_real,args.approval_scope,"selection")
        with serial_lock(args.output):
            for item in items:
                print(freeze(args.output,item,args.approve_real,args.approval_scope))
    else:
        execute(manifest,args)


if __name__=="__main__":
    main()


