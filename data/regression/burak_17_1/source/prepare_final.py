"""Create v17.1 from an audited v17 archive, or rebuild from v17.1 itself."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

V17_SHA="62c46af4f7a8ac9ec643a44b5e8404e309f054c44fef6187e231800e507b937e"
DAY=pd.Timedelta(days=1)
KEY=["series_id","reference_date"]
NAMES={"daily":"daily_regression_dataset.parquet","weekly":"weekly_4h_regression_dataset.parquet",
       "monthly":"monthly_6h_regression_dataset.parquet"}
RENAMES={f"origin_{c}":f"reference_{c}" for c in ("month","year","month_sin","month_cos")}
RANGES={"daily":7,"weekly":28}
RENAMES["origin_month"]="reference_month_number"
TEMPLATES=("prepare_final.py","load_model_data.py","verify_final.py","README.md",
           "data_dictionary.md","CODEX_INTEGRATION_GUIDE.md","RESUL_UYUM.md","requirements.txt")


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def dump(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def read(p):return json.loads(p.read_text(encoding="utf-8"))


def save(p,frame):frame.to_parquet(p,index=False,compression="zstd")


def cv_members(frame,cfg,res,first7=False):
    origin=frame.reference_date
    if res=="monthly":
        start,end=frame.target_start_date,frame.target_end_date
    else:
        start,end=origin+DAY,origin+(7 if first7 else RANGES[res])*DAY
    for i,(lo,hi,a,b) in enumerate(cfg["cv"][res],1):
        frame[f"cv_fold_{i}"]=np.select([start.ge(lo)&end.le(hi),start.ge(a)&end.le(b)],
                                      ["train","validation"],default="")
    return frame


def quality(f,cfg,res):
    p=cfg["quality"][res]
    if res=="daily":return f.target_min_price.notna()&f.target_max_price.notna()
    if res=="weekly":return f.complete_archive_target&f.target_observation_count.ge(p["minimum_days"])
    days=(f.target_end_date-f.target_start_date).dt.days+1
    return (f.complete_archive_target & f.target_observation_count.ge(np.ceil(days*p["minimum_calendar_ratio"]))
            &f.target_observed_sections.ge(p["minimum_sections"]))


def prepare(source,out):
    if not source.is_file():raise FileNotFoundError(f"Kaynak ZIP bulunamadı: {source}")
    out.mkdir(parents=True,exist_ok=False)
    with ZipFile(source) as z:
        current="integration_manifest.json" in z.namelist()
        if not current and sha(source)!=V17_SHA:raise ValueError("Girdi denetlenmiş v17 ZIP ile eşleşmiyor.")
        for n in z.namelist():
            if Path(n).name!=n:raise ValueError("ZIP üyeleri düz dosya yapısında olmalı.")
            copy=n.endswith(".parquet") or n in {
                "split_config.json","feature_schema.json","common_feature_dictionary.csv",
                "product_coverage_report.csv","external_source_availability.csv","external_candidates_daily.csv",
                "TEST_DONEMI_ONCEKI_KULLANIM.md","v16_RAPOR.md"}
            if copy:z.extract(n,out)
    for n in TEMPLATES:
        shutil.copyfile(Path(__file__).with_name(n),out/n)
    cfg=read(out/"split_config.json")
    for k in ("monthly_calendar_coverage_candidates","observation_threshold_candidates","selection_policy","strategy_17"):
        cfg.pop(k,None)
    for r in RANGES:
        cfg["cv"][r]=[[lo,hi.replace("-10-25","-10-26"),a,b] for lo,hi,a,b in cfg["cv"][r]]
    cfg["window_membership"]={"daily":"full_7d","weekly":"full_28d","monthly":"per_horizon",
                              "monthly_secondary":"full_six_month"}
    cfg["quality"]={"daily":{"observed_target":True,"first_week_evaluation_minimum":4},
                    "weekly":{"minimum_days":4,"alternative_days":[3,5]},
                    "monthly":{"minimum_calendar_ratio":.4,"minimum_sections":3,"alternative_ratios":[.3,.5,.6],
                               "rounding":"ceil","sections":[[1,7],[8,14],[15,21],[22,28],[29,31]]}}
    cfg["fit_policy"]="Earliest eligible evaluation origin per main scope, shared across E0–E3 and sensitivity. Label available at period end +1 day."
    cfg["test_period_note"]="Tarihsel kronolojik test dönemi. Daha önce puanlandı."
    dump(out/"split_config.json",cfg)
    schema=read(out/"feature_schema.json")
    m=pd.read_parquet(out/"common_monthly_features.parquet")
    m=m.rename(columns=RENAMES) if "reference_year" not in m else m.drop(columns=["origin_year","origin_month","origin_month_sin","origin_month_cos"])
    for c in ("year","month"):m[f"origin_{c}"]=getattr(m.reference_date.dt,c).astype("int16")
    angle=2*np.pi*(m.origin_month-1)/12
    m["origin_month_sin"],m["origin_month_cos"]=np.sin(angle),np.cos(angle)
    assert m.reference_date.min()==pd.Timestamp("2016-03-01")
    save(out/"common_monthly_features.parquet",m)
    pd.DataFrame([dict(eski=k,yeni=v,anlam="Tamamlanan referans ayının takvim değeri veya döngü kodu",
                            tur=str(m[v].dtype),tablo="common_monthly_features.parquet",
                            model_izni="Aylık E0–E3 referans takvimi; gerçek origin takvimi denetim için",
                            resul="Referans ayı için yeniden adlandırılan alanı kullan",
                            codex="Eski X adını yeni referans adıyla eşleştir") for k,v in RENAMES.items()
                  ]).to_csv(out/"monthly_calendar_mapping.csv",index=False)
    sc=schema["resolutions"]["monthly"]
    sc["base_X"]=[RENAMES.get(c,c) for c in sc["base_X"]]
    fit={}; fitrows=[]; select=[]; sens=[]; summary=[]; cls=[]
    for res,name in NAMES.items():
        f=pd.read_parquet(out/name)
        old_good=quality(f,cfg,res)
        if res in RANGES:cv_members(f,cfg,res)
        if res!="daily":
            assert old_good.equals(f.main_observation_eligible)
        save(out/name,f)
        shared=pd.read_parquet(out/f"classification_shared_{res}.parquet")
        assert shared[KEY+["horizon"]].equals(f[KEY+["horizon"]])
        if res in RANGES:
            for i in (1,2,3):shared[f"cv_fold_{i}"]=f[f"cv_fold_{i}"]
        if res=="monthly":
            obs=pd.read_parquet(out/"monthly_price_observations.parquet",columns=["series_id","reference_month","observation_count","calendar_days","complete_archive_month"])
            mask=obs.set_index(["series_id","reference_month"]).reindex(pd.MultiIndex.from_frame(f[["series_id","reference_month"]]))
            refs=clean_sections(out).reindex(mask.index,fill_value=0)
            shared["reference_observation_count"]=mask.observation_count.to_numpy()
            shared["reference_calendar_coverage"]= (mask.observation_count/mask.calendar_days).to_numpy()
            shared["reference_observed_sections"]=refs.to_numpy()
            shared["reference_main_eligible"]=(mask.complete_archive_month.to_numpy() &
                (mask.observation_count>=np.ceil(.4*mask.calendar_days)).to_numpy() & refs.ge(3).to_numpy() &
                shared.reference_period_mid_mean.notna().to_numpy())
            shared["reference_month"]=f.reference_month
        save(out/f"classification_shared_{res}.parquet",shared)
        fit[res]={}
        transitions=[("final_validation","split",["train"],"validation"),("test_refit","split",["train","validation"],"test"),
                     *[(f"cv_fold_{i}",f"cv_fold_{i}",["train"],"validation") for i in (1,2,3)]]
        for stage,col,parts,ev in transitions:
            score=f[col].eq(ev)&old_good
            cutoff=f.loc[score,"reference_date"].min()
            fit[res][stage]=dict(model_fit_date=str(cutoff.date()),fit_memberships=parts,membership_column=col)
            candid=f[col].isin(parts)&old_good
            avail=f.label_available_at.le(cutoff)
            use=candid&avail
            assert f.loc[use,"reference_date"].le(cutoff).all()
            fitrows.append(dict(resolution=res,stage=stage,fit_cutoff=str(cutoff.date()),fit_rows=int(use.sum()),
                                late_labels=int((candid&~avail).sum()),score_rows=int(score.sum()),
                                fit_series=f.loc[use,"series_id"].nunique(),score_series=f.loc[score,"series_id"].nunique()))
        for stage,col,ev,deadline in [("cv_to_main",f"cv_fold_{i}","validation","final_validation") for i in (1,2,3)]+[("validation_to_test","split","validation","test_refit")]:
            end=pd.Timestamp(fit[res][deadline]["model_fit_date"])
            val=f[col].eq(ev)&old_good
            good=val&f.label_available_at.le(end)
            select.append(dict(resolution=res,stage=stage,member=col,decision_cutoff=str(end.date()),
                               eligible=int(val.sum()),available=int(good.sum()),late=int((val&~good).sum())))
        for split in ("train","validation","test"):
            g=f[f["split"].eq(split)&old_good]
            for horizon,frame in g.groupby("horizon"):
                summary.append(dict(resolution=res,split=split,horizon=horizon,rows=len(frame),series=frame.series_id.nunique(),
                                    origins=frame.reference_date.nunique()))
        if res in ("weekly","monthly"):
            for rate in ([3,4,5] if res=="weekly" else [.3,.4,.5,.6]):
                days=(f.target_end_date-f.target_start_date).dt.days+1
                enough=f.target_observation_count.ge(rate if res=="weekly" else np.ceil(rate*days))
                if res=="monthly":enough &= f.target_observed_sections.ge(3)
                for part in ("train","validation"):
                    active=f["split"].eq(part) & f.complete_archive_target & f[sc_target(schema,res)].notna()
                    good=f[active&enough]
                    member="split" if res=="weekly" else "full_six_month_split"
                    complete=good.loc[good[member].eq(part)].groupby(KEY).size().eq(4 if res=="weekly" else 6)
                    sens.append(dict(resolution=res,threshold=rate,split=part,eligible=len(good),
                                     lost=int(active.sum())-len(good),series=good.series_id.nunique(),
                                     categories=good.category.nunique(),complete_pairs=int(complete.sum())))
    first=pd.read_parquet(out/"classification_shared_first_7d.parquet")
    for c in ("target_week_start","target_week_end","reference_date","label_available_at"):first[c]=pd.to_datetime(first[c])
    cv_members(first,cfg,"daily",first7=True)
    save(out/"classification_shared_first_7d.parquet",first)
    for n in (3,4,5):
        cond=first[f"paired_eligible_ge_{n}"]
        for col in ("split","cv_fold_1","cv_fold_2","cv_fold_3"):
            score=cond&first[col].eq("validation")
            cutoff=first.loc[score,"reference_date"].min()
            train=cond&first[col].eq("train")
            cls.append(dict(minimum=n,membership=col,train=int(train.sum()),validation=int(score.sum()),
                            first_origin=str(cutoff.date()),late=int((train&first.label_available_at.gt(cutoff)).sum())))
    for name,rows in [("fit_report",fitrows),("selection_access_report",select),("sensitivity_report",sens),
                      ("horizon_distribution_report",summary),("resul_reference_report",cls)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    dump(out/"fit_config.json",fit)
    schema["version"]="17.1"
    dump(out/"feature_schema.json",schema)
    tasks=[]
    for r,spec in schema["resolutions"].items():
        required=[NAMES[r],spec["history_file"],f"external_{r}.parquet","fit_config.json","split_config.json","feature_schema.json"]
        roles={k:pq.ParquetFile(out/k).schema_arrow for k in required if k.endswith(".parquet")}
        fields={field.name:str(field.type) for sch in roles.values() for field in sch}
        for target in spec["training_Y"]:
            tasks.append(dict(resolution=r,target=target,files={k:sha(out/k) for k in required},
                key=KEY+["horizon"],forecast_origin="reference_date",target_available_at="label_available_at",
                nominal_split="split",cv=[f"cv_fold_{i}" for i in (1,2,3)],fit=fit[r],types=fields,
                categorical=spec["categorical"],quality=cfg["quality"][r],
                allowlist={k:spec["base_X"]+g["external_X"] for k,g in spec["experiments"].items() if g["enabled"]},
                forbidden=spec["split_and_quality_fields"]+spec["training_Y"]+[spec["derived_evaluation_Y"]]))
    dump(out/"integration_manifest.json",dict(version="17.1",source_v17_sha256=V17_SHA,tasks=tasks,
          loader_sha256=sha(out/"load_model_data.py"),dictionary_sha256=sha(out/"data_dictionary.md")))


def clean_sections(out):
    x=pd.read_parquet(out/"clean_hal_daily.parquet",columns=["series_id","date"])
    return ((x.date.dt.day-1)//7).groupby([x.series_id,x.date.dt.strftime("%Y-%m")]).nunique()


def sc_target(schema,res):return schema["resolutions"][res]["training_Y"][0]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    prepare(a.source,a.out)
