"""Burak 17.1 adapter. Keeps package bytes separate from local training tables."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common.data.regression_acceptance import guard_observation_thresholds
from reproduction import sha,strict_source

KEY=["series_id","reference_date","horizon"]
TARGET_DATES=["target_start_date","target_end_date","label_available_at"]
CAL={"target_month_number":"month","target_weekday":"weekday","target_iso_week":"iso_week",
     "target_year":"year","target_day_of_year":"day_of_year","target_is_weekend":"is_weekend"}
SOURCE_VERSION="burak-17.1"


def doc(root,name):
    return json.loads((root/name).read_text(encoding="utf-8-sig"))


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def local_batches(root,resolution,experiment="E0",**kwargs):
    guard_observation_thresholds(kwargs.get("fit_for") or kwargs.get("split","train"),kwargs.get("minimum"),kwargs.get("min_coverage"))
    spec=importlib.util.spec_from_file_location("burak_17_1_loader",root/"load_model_data.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield from mod.model_batches(root,resolution,experiment,**kwargs)


def quality(frame,resolution,targets):
    accepted=frame[targets].notna().all(axis=1)
    if resolution=="weekly":
        accepted &= frame.complete_archive_target & frame.target_observation_count.ge(4)
    if resolution=="monthly":
        days=(frame.target_end_date-frame.target_start_date).dt.days+1
        accepted &= frame.complete_archive_target & frame.target_observation_count.ge(np.ceil(.4*days)) & frame.target_observed_sections.ge(3)
    return accepted


def selection_and_membership(frame,resolution,configuration,fit,accepted):
    from common.data.dataset import DatasetSchema
    from common.splitting.temporal import expected_windows
    schema=DatasetSchema(resolution,"regression","unused",("horizon",),(),origin="reference_date",
                         monthly_origin_policy="include_origin_month_on_first_day")
    start,end=expected_windows(frame,schema)
    if (not frame.target_start_date.eq(start).all() or not frame.target_end_date.eq(end).all()
            or not frame.label_available_at.eq(end+pd.Timedelta("1 day")).all()):
        raise ValueError(f"Horizon veya +1 tarih uyuşmazlığı: {resolution}")
    if resolution!="monthly":
        start,end=expected_windows(frame,schema,full=True)
    sections=configuration["sections"][resolution]
    for part,first,last in sections:
        if not frame["split"].eq(part).equals(start.ge(first)&end.le(last)):
            raise ValueError(f"Nominal ana üyelik uyuşmazlığı: {resolution}/{part}")
    details=[]
    for fold,dates in enumerate(configuration["cv"][resolution],1):
        a,b,c,d=dates
        name=f"cv_fold_{fold}"
        if not frame[name].eq("train").equals(start.ge(a)&end.le(b)) or not frame[name].eq("validation").equals(start.ge(c)&end.le(d)):
            raise ValueError(f"Nominal CV üyeliği uyuşmazlığı: {resolution}/{name}")
        details.append((name,name,frame[name].eq("train"),frame[name].eq("validation")))
    details.extend([
        ("final_validation","split",frame["split"].eq("train"),frame["split"].eq("validation")),
        ("test_refit","split",frame["split"].isin(["train","validation"]),frame["split"].eq("test"))])
    fits=[]; selections=[]
    for name,member,train,score in details:
        cut=fit[name]["model_fit_date"]
        nominal_train=train & accepted
        actual_eval=score & accepted
        late=frame.label_available_at.gt(cut)
        first=frame.loc[actual_eval,"reference_date"].min()
        if pd.Timestamp(cut)!=first:
            raise ValueError(f"Fit kesimi ilk uygun origin ile uyuşmuyor: {resolution}/{name}: {cut} != {first}")
        fits.append(dict(resolution=resolution,stage=name,fit_cutoff=cut,fit_rows=int((nominal_train&~late).sum()),
                         late_labels=int((nominal_train&late).sum()),score_rows=int(actual_eval.sum()),
                         late_accepted=0,bad_quality_accepted=0))
        if name!="test_refit":
            decision=fit["test_refit" if name=="final_validation" else "final_validation"]["model_fit_date"]
            later=frame.label_available_at.gt(decision)
            selections.append(dict(resolution=resolution,stage="validation_to_test" if name=="final_validation" else "cv_to_main",
                                   member=member,decision_cutoff=decision,eligible=int(actual_eval.sum()),
                                   available=int((actual_eval&~later).sum()),late=int((actual_eval&later).sum())))
    return fits,selections


def materialize(root,out,resolution,spec,config,fit,material_path):
    raw=pq.ParquetFile(root/spec["target_file"])
    raw_names=raw.schema_arrow.names
    targets=spec["training_Y"]
    columns=KEY+TARGET_DATES+targets+["split","cv_fold_1","cv_fold_2","cv_fold_3",
                                      "target_observation_count","complete_archive_target"]
    if resolution=="monthly":
        columns+=["target_observed_sections"]
    original=pd.read_parquet(root/spec["target_file"],columns=columns)
    if original.duplicated(KEY).any():
        raise ValueError(f"Kaynak seri/origin/horizon anahtarı yineleniyor: {resolution}")
    accepted=quality(original,resolution,targets)
    fits,selections=selection_and_membership(original,resolution,config,fit,accepted)
    del original,accepted
    e3=spec["base_X"]+spec["experiments"]["E3"]["external_X"]
    external_cols=spec["experiments"]["E3"]["external_X"]
    virtual={"origin_month","origin_day_of_week"} if resolution=="daily" else set()
    lookup=[f for f in spec["base_X"] if f not in raw_names and f not in virtual]
    if resolution=="daily":
        lookup+=["last_min_price","last_max_price"]
    hist=pd.read_parquet(root/spec["history_file"],columns=list(dict.fromkeys([*KEY[:2],*lookup]))).set_index(KEY[:2],verify_integrity=True)
    ext=pd.read_parquet(root/f"external_{resolution}.parquet",columns=["reference_date","fx_available_date","diesel_available_date",*external_cols])
    for date in ("fx_available_date","diesel_available_date"):
        ext[date]=pd.to_datetime(ext[date],format="ISO8601",errors="raise")
    ext=ext.set_index("reference_date",verify_integrity=True)
    raw_projection=list(dict.fromkeys(columns+[f for f in e3 if f in raw_names]+
        [f for f in ("baseline_recent_min","baseline_recent_max","baseline_seasonal_min","baseline_seasonal_max") if f in raw_names]))
    output=out/f"{resolution}.parquet"
    writer=None
    loaded=0
    try:
        for batch in raw.iter_batches(batch_size=45000,columns=raw_projection):
            part=batch.to_pandas()
            part=part.loc[quality(part,resolution,targets)&part["split"].ne("")].reset_index(drop=True)
            if part.empty: continue
            indices=hist.index.get_indexer(pd.MultiIndex.from_frame(part[KEY[:2]]))
            date_ix=ext.index.get_indexer(part.reference_date)
            if (indices<0).any() or (date_ix<0).any():
                raise ValueError(f"Özellik birleştirme anahtarı eksik: {resolution}")
            past=hist.take(indices).reset_index(drop=True)
            derived={}
            for name in spec["base_X"]:
                value=(part[name] if name in part else part.reference_date.dt.month if name=="origin_month" and name in virtual
                       else part.reference_date.dt.dayofweek if name=="origin_day_of_week" and name in virtual else past[name])
                derived[name]=value.astype(np.int8) if pd.api.types.is_bool_dtype(value) else value
            ext_part=ext.take(date_ix).reset_index(drop=True)
            for name in external_cols:
                release="diesel_available_date" if name.startswith("diesel") else "fx_available_date"
                values=ext_part[name]
                if (values.notna() & (ext_part[release].isna()|ext_part[release].gt(part.reference_date))).any():
                    raise ValueError(f"Dış etken yayın tarihi güvenli değil: {resolution}/{name}")
                derived[name]=values
            data=pd.DataFrame(derived|{name:part[name] for name in KEY+TARGET_DATES+targets})
            for name in ("fx_available_date","diesel_available_date"):
                data[name]=ext_part[name]
            for name in ("target_observation_count","target_observed_sections"):
                if name in part: data[name]=part[name]
            if resolution=="daily":
                data["adapter_observed"]=part.target_observation_count.eq(1)
            for kind in ("min","max"):
                name=f"baseline_recent_{kind}"
                data["adapter_"+name]=part[name] if name in part else past[f"last_{kind}_price"]
                name=f"baseline_seasonal_{kind}"
                data["adapter_"+name]=part[name]
            for i in range(1,4):
                data[f"member_fold_{i}"]=part[f"cv_fold_{i}"].map({"train":"train","validation":"evaluation"}).fillna("excluded")
            data["member_validation"]=part["split"].map({"train":"train","validation":"evaluation"}).fillna("excluded")
            data["member_final_test"]=part["split"].map({"train":"train","validation":"train","test":"evaluation"}).fillna("excluded")
            table=pa.Table.from_pandas(data,preserve_index=False)
            if writer is None: writer=pq.ParquetWriter(output,table.schema,compression="zstd")
            writer.write_table(table.cast(writer.schema))
            loaded+=len(data)
    finally:
        if writer: writer.close()
    print(resolution,loaded,flush=True)
    sha_local=sha(output)
    rule=({"observed":"adapter_observed"} if resolution=="daily" else
          {"target_days":"target_observation_count"} if resolution=="weekly" else
          {"target_days":"target_observation_count","target_sections":"target_observed_sections"})
    members={name:"member_"+name for name in ("fold_1","fold_2","fold_3","validation","final_test")}
    shared=sha(root/spec["history_file"])
    groups={}; tasks=[]
    for kind,target in zip(("minimum","maximum"),targets):
        suffix=kind[:3]
        groups={}
        for group,details in spec["experiments"].items():
            if group not in {"E0","E1","E2","E3"} or not details["enabled"]: continue
            names=spec["base_X"]+details["external_X"]
            external={name:"diesel_available_date" if name.startswith("diesel") else "fx_available_date"
                      for name in details["external_X"]}
            metadata=[f"adapter_baseline_recent_{suffix}",f"adapter_baseline_seasonal_{suffix}"]
            schema=dict(resolution=resolution,task="regression",target=target,series="series_id",origin="reference_date",
                        start=TARGET_DATES[0],end=TARGET_DATES[1],available=TARGET_DATES[2],keys=KEY,
                        numeric=[name for name in names if name not in spec["categorical"]],
                        categorical=spec["categorical"],feature_order=names,external=external,metadata=metadata,
                        forbidden=list(set(spec["split_and_quality_fields"]+targets+[spec["derived_evaluation_Y"]])-
                                       set(CAL)),calendar={name:CAL[name] for name in names if name in CAL},
                        observation_columns=rule,membership_columns=members,
                        monthly_origin_policy="include_origin_month_on_first_day" if resolution=="monthly" else "next_month")
            schema["forbidden"].sort()
            groups[group]=dict(data_path=str(material_path/f"{resolution}.parquet"),dataset_sha256=sha_local,
                               data_version=SOURCE_VERSION,schema=schema,
                               baseline_column=metadata[0],seasonal_baseline_column=metadata[1],
                               window_policy="horizon" if resolution=="monthly" else "full",
                               feature_contract_version=SOURCE_VERSION,last_known_source_date="2026-10-26")
        tasks.append(dict(resolution=resolution,task="regression",target_type=kind,groups=groups,
                          cv_selection_cutoff=fit["final_validation"]["model_fit_date"],
                          test_selection_cutoff=fit["test_refit"]["model_fit_date"],pilot_row_limit=12000))
    return tasks,fits,selections,shared


def integrate(root,out,material_path,clean):
    hashes=strict_source(root)
    release=doc(root,"integration_manifest.json")
    schema=doc(root,"feature_schema.json")["resolutions"]
    fit=doc(root,"fit_config.json")
    config=doc(root,"split_config.json")
    if len(release["tasks"])!=6 or release["version"]!="17.1":
        raise ValueError("Burak manifest görev sözleşmesi uyumsuz")
    a=pd.read_csv(clean,parse_dates=["date"]).sort_values(["series_id","date"]).reset_index(drop=True)
    b=pd.read_parquet(root/"clean_hal_daily.parquet").sort_values(["series_id","date"]).reset_index(drop=True)
    if len(a)!=307481 or a.series_id.nunique()!=231:
        raise ValueError("Temiz HAL satır/seri sayısı uyuşmuyor")
    if not b.has_observation.eq(True).all(): raise ValueError("Temiz HAL gözlem bayrağı uyuşmuyor")
    b=b.drop(columns="has_observation")
    pd.testing.assert_frame_equal(a[b.columns],b,check_dtype=False,rtol=1e-10,atol=1e-8)
    out.mkdir(parents=True,exist_ok=False)
    tasks,fits,selections,shared=[],[],[],{}
    for resolution in ("daily","weekly","monthly"):
        t,f,s,h=materialize(root,out,resolution,schema[resolution],config,fit[resolution],material_path)
        for task in t:
            e0=task["groups"]["E0"]["schema"]
            original=next(row for row in release["tasks"] if row["resolution"]==resolution and row["target"]==e0["target"])
            for group,entry in task["groups"].items():
                if entry["schema"]["feature_order"]!=original["allowlist"][group]:
                    raise ValueError("Özgün özellik sırası/izin listesi değişti")
        tasks.extend(t); fits.extend(f); selections.extend(s); shared[resolution]=h
    verified=pd.DataFrame(fits)
    reported=pd.read_csv(root/"fit_report.csv")
    pd.testing.assert_frame_equal(verified[reported.columns.intersection(verified.columns)].sort_values(["resolution","stage"]).reset_index(drop=True),
                                  reported[reported.columns.intersection(verified.columns)].sort_values(["resolution","stage"]).reset_index(drop=True))
    pd.testing.assert_frame_equal(pd.DataFrame(selections),pd.read_csv(root/"selection_access_report.csv"))
    write(out/"training_manifest.json",{"tasks":sorted(tasks,key=lambda x:("daily","weekly","monthly").index(x["resolution"]))})
    write(out/"source_identity.json",dict(hal_source_sha256=sha(clean),files=hashes,history_hashes=shared))
    verified.to_csv(out/"fit_rows.csv",index=False)
    pd.DataFrame(selections).to_csv(out/"selection_access.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("source","output","project_data","clean_hal"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    integrate(args.source,args.output,args.project_data,args.clean_hal)




