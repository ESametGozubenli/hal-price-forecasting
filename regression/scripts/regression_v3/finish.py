"""Freeze all V3 choices, then evaluate and package only the chosen systems."""
from datetime import datetime,timezone
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

from common.evaluation.metrics import regression_metrics
from common.evaluation.uncertainty import apply_monthly_intervals, calibrate_monthly, interval_metrics
from common.splitting.temporal import split_fold
from common.training.artifacts import digest,write_json
from common.training.checkpoints import Journal,atomic_json,serial_lock
from common.training.selection import evaluate_price_pair
import run as r
import study as s
from v3_system import ForecastSystem


def archived_test(task,version):
    candidates=[]
    if version=="V1":
        desired=r.cli.read_frozen(r.V1,task.item)
        root=r.V1
        def match(k):
            return k["stage"]=="test" and (k["resolution"],k["task"],k["target_type"])==r.cli.tag(task.item) and k["algorithm"]==desired["algorithm"]
    else:
        root=r.V2
        desired=r.read(r.PROJECT/"configs/monthly_v2"/f"selection-{task.target}.json")
        def match(k):
            return k["stage"]=="final_test" and k["target"]==task.target and k["candidate"]==desired["candidate"]
    for status in root.glob("*/status.json"):
        entry=r.read(status)
        if entry["status"]=="COMPLETED" and match(entry["identity"]):
            result=Journal(root,entry["identity"]).completed()
            if result:
                candidates.append(result)
    folder,=candidates
    frame=pd.read_csv(folder/"predictions.csv",dtype={"series_id":"string"}).rename(columns={"reference_date":"forecast_origin"})
    return r.rowset(frame)


def pairs(a,b,policy):
    keys=[k for k in r.KEYS if k!="fold"]
    names=keys+["actual","prediction","target_available_at","evaluation"]
    paired=a.reset_index()[names].merge(b.reset_index()[names],on=keys,suffixes=("_min","_max"),validate="one_to_one")
    for name in ("target_available_at","evaluation"):
        assert paired[f"{name}_min"].eq(paired[f"{name}_max"]).all()
        paired[name]=paired.pop(f"{name}_min")
        paired.pop(f"{name}_max")
    paired=paired.rename(columns={"prediction_min":"predicted_min","prediction_max":"predicted_max"})
    use=np.isfinite(paired[["actual_min","actual_max","predicted_min","predicted_max"]]).all(axis=1)
    return evaluate_price_pair(paired.loc[use],policy=policy)


def freeze(items):
    choices={}
    for item in items:
        task=r.Task(item)
        path=r.CONFIG/f"{task.tag}.json"
        decision=r.read(path)
        assert decision["tag"]==task.tag and decision["cutoff"]==task.selection
        assert decision["source_hash"]==task.group["dataset_sha256"]
        choices[path.name]=digest(path)
    calibration={}
    if not (r.CONFIG/"freeze_sha256.json").exists():
        val={}
        for target in ("minimum","maximum"):
            path=r.REPORT/f"monthly-{target}_final_validation_predictions.csv"
            data=pd.read_csv(path,dtype={"series_id":"string"})
            val[target]=r.rowset(data)
            proof=r.read(r.CONFIG/f"monthly-{target}.json")
            out=calibrate_monthly(data.assign(partition="validation",out_of_sample=True),min_samples=100,cutoff=proof["cutoff"])
            name=f"calibration-{target}.csv"
            out.to_csv(r.CONFIG/name,index=False)
            calibration[name]=digest(r.CONFIG/name)
        policy=r.read(r.CONFIG/"monthly-minimum.json")["correction_policy"]
        pair,_=pairs(val["minimum"],val["maximum"],policy)
        adjusted="predicted_midpoint" if policy=="raw" else "corrected_midpoint"
        midpoint=pair.assign(actual=pair.actual_midpoint,prediction=pair[adjusted],partition="validation",out_of_sample=True)
        out=calibrate_monthly(midpoint,min_samples=100,cutoff="2025-05-01")
        out.to_csv(r.CONFIG/"calibration-midpoint.csv",index=False)
        calibration["calibration-midpoint.csv"]=digest(r.CONFIG/"calibration-midpoint.csv")
        atomic_json(r.CONFIG/"freeze_sha256.json",{"choices":choices,"calibration":calibration,
                    "frozen_at":datetime.now(timezone.utc).isoformat()})
    gate=r.read(r.CONFIG/"freeze_sha256.json")
    assert choices==gate["choices"]
    for name,expected in gate["calibration"].items():
        assert digest(r.CONFIG/name)==expected
    return gate


def legacy_path(task,label,purpose):
    if label==task.v1:
        root=r.PROJECT/"regression/models/burak_17_1"/purpose/task.res/task.target
        files=list(root.rglob("pipeline.joblib"))
        path,=files
        return path
    if task.res=="monthly":
        frozen=r.read(r.PROJECT/"configs/monthly_v2"/f"selection-{task.target}.json")
        if label=="V2-"+frozen["winner"]:
            return r.PROJECT/"regression/models/monthly_v2"/purpose/task.target/"pipeline.joblib"
    return None


def system_for(task,decision,purpose,gate,ledger):
    models={}
    manifests={}
    for label,spec in decision["specs"].items():
        path=legacy_path(task,label,purpose)
        if path is None:
            stage="final_test" if purpose=="evaluation" else "deployment"
            fold=task.test if purpose=="evaluation" else None
            _,obs,folder=s.experiment(task,label,spec,fold,stage,fixed=decision["fixed_iterations"][label])
            path=folder/"pipeline.joblib"
            ledger.append(dict(task=task.tag,purpose=purpose,component=label,status="journal",path=str(path)))
        else:
            ledger.append(dict(task=task.tag,purpose=purpose,component=label,status="reused",path=str(path)))
            obs=r.read(path.with_name("metadata.json"))
            expected=task.test.cutoff if purpose=="evaluation" else task.item["deployment"]["model_fit_cutoff"]
            saved_cut=obs.get("fit_cutoff",obs.get("fold",{}).get("cutoff"))
            assert str(saved_cut).split("T")[0]==expected,(path,saved_cut,expected)
            assert obs.get("dataset_sha256",obs.get("source_sha256"))==task.group["dataset_sha256"],path
            assert obs.get("algorithm",obs.get("candidate",{}).get("algorithm"))==spec["algorithm"],path
        model=joblib.load(path)
        features=obs.get("feature_order",list(task.schema.features)+[x[0] for x in spec["ratios"]])
        models[label]=(model,spec|{"features":features})
        manifests[label]=dict(sha256=digest(path),metadata=obs,origin="archive" if legacy_path(task,label,purpose) else "V3")
    refs={"baseline_reference":task.base,"baseline_seasonal":task.seasonal}
    series=task.frame[task.schema.series].dropna().unique()
    return ForecastSystem(decision["rule"],models,list(task.schema.features),task.item["deployment"]["last_known_source_date"],
                          refs,series),manifests


def usable_columns(task,model):
    fields=list(task.schema.features)+[task.base,task.seasonal]
    for component, spec in model.models.values():
        if spec["reference"]:
            fields.append(spec["reference"])
    return list(dict.fromkeys(fields))


def package(task,decision,purpose,system,components,sample):
    dest=r.MODELS/purpose/task.tag
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/"pipeline.joblib"
    X=sample.loc[:,usable_columns(task,system)]
    predictions=system.predict(X)
    assert np.isfinite(predictions).any()
    joblib.dump(system,path)
    for mod in ("v3_system","v2_model"):
        module=__import__(mod)
        shutil.copy2(module.__file__,dest/f"{mod}.py")
    X.to_parquet(dest/"reload_input.parquet",index=False)
    np.save(dest/"reload_expected.npy",predictions)
    shutil.copy2(r.CONFIG/f"{task.tag}.json",dest/"selection.json")
    write_json(dest/"feature_schema.json",r.asdict(task.schema)|{
        "engineered_features":{label:spec["ratios"] for label,spec in decision["specs"].items()},
        "runtime_inputs":usable_columns(task,system)})
    write_json(dest/"metadata.json",{"purpose":purpose,"model_version":f"regression-v3-{task.tag}",
        "resolution":task.res,"target":task.target,"horizons":list(range(1,r.MAX_H[task.res]+1)),
        "data_version":"burak-17.1","dataset_sha256":task.group["dataset_sha256"],
        "fit_cutoff":task.test.cutoff if purpose=="evaluation" else task.item["deployment"]["model_fit_cutoff"],
        "forecast_origin":task.item["deployment"]["forecast_origin"] if purpose=="deployment" else None,
        "observed_until":task.item["deployment"]["last_known_source_date"],"external_dependencies":[],
        "reference_contract":system.references,"rule":decision["rule"],"versions":r.versions(),
        "components":components,"selection_sha256":digest(dest/"selection.json")})
    env=os.environ.copy()
    env.update(PYTHONPATH=str(r.PROJECT),PYTHONDONTWRITEBYTECODE="1",PYTHONIOENCODING="utf-8")
    test="import joblib,pandas as pd,numpy as np; m=joblib.load('pipeline.joblib'); p=m.predict(pd.read_parquet('reload_input.parquet')); np.testing.assert_allclose(p,np.load('reload_expected.npy'),equal_nan=True)"
    subprocess.run([sys.executable,"-B","-c",test],cwd=dest,env=env,check=True)
    atomic_json(dest/"SHA256.json",{p.name:digest(p) for p in dest.iterdir() if p.is_file() and p.name!="SHA256.json"})
    return {"task":task.tag,"purpose":purpose,"folder":str(dest),"sha256":digest(path),"reload":"passed"}


def result(task,chosen,gate,ledger,packages):
    _,evaluation,_=split_fold(task.frame,task.schema,task.test,task.policy,validated=True)
    observation=task.output_frame(evaluation)
    observation["fold"]="final_test"
    observation["evaluation"]="final_test"
    models,components=system_for(task,chosen,"evaluation",gate,ledger)
    X=evaluation.loc[:,usable_columns(task,models)]
    observation["prediction"],observation["model_id"]=models.predict_with_trace(X)
    primary=chosen["rule"]
    if primary["kind"]=="fallback":
        original=models.rule
        models.rule=primary["primary"]
        observation["primary_prediction"]=models.predict(X)
        models.rule=original
    else:
        observation["primary_prediction"]=observation.prediction
    computed=r.rowset(observation)
    versions={"V1":archived_test(task,"V1"),"V3 E0":computed}
    if task.res=="monthly":
        versions["V2"]=archived_test(task,"V2")
    for name,frame in versions.items():
        s.aligned(computed,frame)
    packages.append(package(task,chosen,"evaluation",models,components,evaluation.iloc[:256]))
    del models
    deployment,components=system_for(task,chosen,"deployment",gate,ledger)
    packages.append(package(task,chosen,"deployment",deployment,components,task.frame.tail(512)))
    computed.reset_index().to_csv(r.REPORT/f"{task.tag}_predictions.csv",index=False)
    return versions


def compare_results(task,versions):
    combined=[]
    test=versions["V3 E0"]
    same=test.loc[s.finite(test)].index
    for version in versions.values():
        same=same.intersection(version.loc[s.finite(version)].index,sort=False)
    views=[("all_common",{k:v.loc[same] for k,v in versions.items()}),("own",versions)]
    for previous in [name for name in versions if name!="V3 E0"]:
        old,new=r.common(versions[previous],test)
        views.append((previous+"_pair",{previous:old,"V3 E0":new}))
    age=[]
    for scope,rows in views:
        for version,data in rows.items():
            combined.append(dict(task=task.tag,scope=scope,version=version,coverage=int(s.finite(data).sum())/len(test),
                                 **r.score(data,task.res)))
    for name,col in (("primary","primary_prediction"),("fallback","prediction")):
        meta=r.score(test,task.res,col)
        age.append(dict(task=task.tag,level=name,coverage=meta["n"]/len(test),
                        fallback_used=int((test.primary_prediction.isna()&test.prediction.notna()).sum()),**meta))
    return combined,age


def metrics_by_groups(task,versions,catalog):
    horizons,groups,baselines=[],[],[]
    test=versions["V3 E0"]
    for version,frame in versions.items():
        matched,_=r.common(frame,test)
        for scope,data in (("own",frame),("matched_V3",matched)):
            frame=data.reset_index()
            for horizon,part in frame.groupby("horizon"):
                horizons.append(dict(task=task.tag,version=version,scope=scope,horizon=horizon,
                    **regression_metrics(part.actual,part.prediction,part.series_id)))
            frame=frame.join(catalog,on="series_id")
            for dimension in ("product_name","category"):
                for name,part in frame.groupby(dimension,dropna=False):
                    groups.append(dict(task=task.tag,version=version,scope=scope,dimension=dimension,label=name,
                                      bias=(part.prediction-part.actual).mean(),**regression_metrics(part.actual,part.prediction,part.series_id)))
            denomin=len(versions["V1"])
            for method,columns in [*[(n,[c]) for n,c in r.CHANNEL.items()],("üçlü",list(r.CHANNEL.values()))]:
                valid=frame.loc[np.isfinite(frame[["actual","prediction",*columns]].to_numpy()).all(axis=1)]
                for col in ("prediction",*columns):
                    baselines.append(dict(task=task.tag,version=version,scope=scope,comparison=method,
                                         column=col,coverage=len(valid)/denomin,**r.score(valid,task.res,col)))
    return horizons,groups,baselines


def intervals(data,label):
    frame=apply_monthly_intervals(data,pd.read_csv(r.CONFIG/f"calibration-{label}.csv"))
    output=[]
    for h,part in frame.groupby("horizon"):
        meta=part.iloc[0]
        output.append(dict(target=label,horizon=int(h),calibration_n=meta.n,calibration_origins=meta.unique_origins,
                           goal=.90,**interval_metrics(part.actual,part.lower,part.upper)))
    r.csv(f"interval_{label}",frame)
    return output


def main():
    with serial_lock(r.OUTPUT):
        items=r.read(r.INPUT/"adapter/final_manifest.json")["tasks"]
        r.verify_protected()
        gate=freeze(items)
        r.log("Altı seçim ve kalibrasyon sabitlendi. Retrospektif süreç başlıyor.")
        summaries,coverages,all_h,all_g,all_b,mid,ints,ledger,bundles,mid_common=[],[],[],[],[],[],[],[],[],[]
        saved={}
        catalog=pd.read_csv(r.INPUT/"source/product_coverage_report.csv",usecols=["series_id","product_name"]).set_index("series_id")
        for item in items:
            task=r.Task(item)
            task.load()
            choice=r.read(r.CONFIG/f"{task.tag}.json")
            data=result(task,choice,gate,ledger,bundles)
            d,c=compare_results(task,data)
            summaries.extend(d)
            coverages.extend(c)
            h,g,b=metrics_by_groups(task,data,catalog)
            all_h.extend(h)
            all_g.extend(g)
            all_b.extend(b)
            saved[(task.res,task.target)]=data
            if task.res=="monthly":
                ints.extend(intervals(data["V3 E0"].reset_index(),task.target))
            r.log(f"{task.tag} paketleri doğrulandı")
            del task
            gc.collect()
        for res in r.PHASES:
            low,high=(saved[res,target] for target in ("minimum","maximum"))
            price_pairs={}
            for version in low:
                policy=r.read(r.CONFIG/f"{res}-minimum.json")["correction_policy"]
                paired,statistics=pairs(low[version],high[version],policy)
                r.csv(f"{res}_{version.replace(' ','_')}_ciftler",paired)
                price_pairs[version]=paired.set_index(["series_id","forecast_origin","target_start","horizon"],
                                                       verify_integrity=True)
                for target,states in statistics.items():
                    for status,out in states.items():
                        mid.append(dict(resolution=res,version=version,target=target,policy=status,
                                        negative=int(paired.negative.sum()),inverted=int(paired.inverted.sum()),**out))
                if res=="monthly" and version=="V3 E0":
                    adjusted="predicted_midpoint" if policy=="raw" else "corrected_midpoint"
                    ints.extend(intervals(paired.assign(actual=paired.actual_midpoint,prediction=paired[adjusted]),"midpoint"))
            all_idx=price_pairs["V3 E0"].index
            for frame in price_pairs.values():
                all_idx=all_idx.intersection(frame.index,sort=False)
            for version,frame in price_pairs.items():
                f=frame.loc[all_idx].reset_index()
                for name in ("predicted_midpoint","corrected_midpoint"):
                    mid_common.append(dict(resolution=res,version=version,policy=name,
                        **regression_metrics(f.actual_midpoint,f[name],f.series_id)))
        for name,rows in (("historical",summaries),("fallback",coverages),("horizons",all_h),("product_category",all_g),
                          ("baselines",all_b),("price_consistency",mid),("intervals",ints),("components",ledger),
                          ("packages",bundles),("midpoint_common",mid_common)):
            r.csv(name,rows)
        protected=r.verify_protected()
        writes=[]
        for status in r.RESULT.glob("*/status.json"):
            record=r.read(status)
            row=record["identity"]
            if record["status"]=="COMPLETED":
                done=Journal(r.RESULT,row).completed()
                meta=r.read(done/"metadata.json")
                writes.append(dict(task=row["tag"],id=record["experiment_id"],label=meta["label"],
                       stage=row["stage"],algorithm=meta["spec"]["algorithm"],representation=meta["spec"]["representation"],
                       features="V3" if meta["spec"]["ratios"] else "E0",fold=row["split"],device=meta["spec"]["device"],
                       started=meta["started"],finished=meta["finished"],seconds=meta["seconds"],
                       peak_ram=meta["peak"]["peak_rss_bytes"],peak_vram=meta["peak"]["peak_gpu_used_mib"],
                       native=meta["native_fits"],status="completed",path=str(done)))
            else:
                writes.append(dict(task=row["tag"],id=record["experiment_id"],stage=row["stage"],fold=row["split"],
                                   status=record["status"].lower(),error=record.get("error"),path=str(status.parent)))
        r.csv("fits",writes)
        started=datetime.fromisoformat(r.read(r.CONFIG/"started.json")["started"])
        write_json(r.REPORT/"complete.json",{"duration_seconds":(datetime.now(timezone.utc)-started).total_seconds(),
            "protected":protected,"new_outer":sum(row["status"]=="completed" for row in writes),
            "native_fits":sum(row.get("native",0) for row in writes),"packages":bundles,"freeze":gate})
        r.log("V3 TARİHSEL DEĞERLENDİRME BİTTİ")


if __name__=="__main__":
    main()
