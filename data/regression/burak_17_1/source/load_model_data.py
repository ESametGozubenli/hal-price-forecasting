"""v17.1 canonical loader. Join by key, then return explicitly permitted X columns."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

VERSION="17.1"
KEYS=["series_id","reference_date"]


def json_file(root,name):
    return json.loads((root/name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def history_index(path,columns):
    h=pd.read_parquet(path,columns=list(columns)).set_index(KEYS)
    if not h.index.is_unique:raise ValueError("Geçmiş özellik anahtarı yineleniyor.")
    return h


def model_batches(directory,resolution,experiment="E0",split="train",fold=None,fit_for=None,
                  for_horizon_only_scoring=False,horizon_only=False,all_horizons=False,minimum=None,
                  min_coverage=None,full_six_months=False,batch_size=50_000,target=None):
    root=Path(directory).resolve()
    specs=json_file(root,"feature_schema.json")["resolutions"]
    cfg=json_file(root,"split_config.json")
    if resolution not in specs or split not in ("train","validation","test") or fold not in (None,1,2,3):
        raise ValueError("Geçersiz çözünürlük, bölüm veya CV katı.")
    if fold and split=="test":raise ValueError("CV içinde kronolojik test yok.")
    spec=specs[resolution]
    exp=spec["experiments"].get(experiment)
    if not exp or not exp["enabled"]:raise ValueError(f"{experiment} etkin bir deney değil.")
    if horizon_only or for_horizon_only_scoring:raise ValueError("Aylık ana üyelik zaten hedef ayı bazında.")
    if full_six_months and (resolution!="monthly" or split=="train" or fit_for):
        raise ValueError("Tam altı ay yalnız aylık ek değerlendirmedir.")
    if all_horizons and resolution in ("daily","monthly"):
        raise ValueError("Günlük ana yol tam 7 gözlem istemez. Aylıkta full_six_months kullanın.")
    policy=cfg["quality"][resolution]
    if minimum is not None and (resolution!="weekly" or minimum not in [policy["minimum_days"],*policy["alternative_days"]]):
        raise ValueError("Haftalık gözlem eşiği 3, 4 veya 5 olmalı.")
    if min_coverage is not None and (resolution!="monthly" or min_coverage not in [policy["minimum_calendar_ratio"],*policy["alternative_ratios"]]):
        raise ValueError("Aylık kapsam %30, %40, %50 veya %60 olmalı.")
    y=list(spec["training_Y"])
    if target is not None:
        name={"min":y[0],"max":y[1]}.get(target,target)
        if name not in y:raise ValueError("Hedef minimum veya maksimum olmalı.")
        y=[name]
    if split=="train":
        fit_for=fit_for or (f"cv_fold_{fold}" if fold else "final_validation")
        if fit_for not in ((f"cv_fold_{fold}",) if fold else ("final_validation","test_refit")):
            raise ValueError("Fit yolu bölüm veya kat ile uyumsuz.")
    elif fit_for:raise ValueError("Fit kesimi yalnız eğitim alt kümesi için.")
    ft=json_file(root,"fit_config.json")[resolution]
    member="split" if fold is None else f"cv_fold_{fold}"
    if full_six_months:member="full_six_month_"+member
    target_file=pq.ParquetFile(root/spec["target_file"])
    target_cols=target_file.schema_arrow.names
    hist_path=root/spec["history_file"]
    hist_cols=pq.ParquetFile(hist_path).schema_arrow.names
    features=spec["base_X"]+exp["external_X"]
    assert len(features)==len(set(features))
    virtual=["origin_month","origin_day_of_week"] if resolution=="daily" else []
    from_target=[c for c in features if c in target_cols and c not in KEYS]
    from_history=[c for c in spec["base_X"] if c not in from_target and c not in virtual]
    missing=set(from_history)-set(hist_cols)
    if missing:raise ValueError(f"Eksik izinli sütunlar: {sorted(missing)}")
    attrs=["product_name","unit","last_min_price","last_max_price","last_mid_price"]
    proj=list(dict.fromkeys([*KEYS,*from_history,*[c for c in attrs if c in hist_cols and c not in target_cols]]))
    hist=history_index(hist_path,tuple(proj))
    extcols=exp["external_X"]
    ext=None
    if extcols:
        ext=pd.read_parquet(root/f"external_{resolution}.parquet",columns=["reference_date",*extcols]).set_index("reference_date")
        if not ext.index.is_unique:raise ValueError("Dış veri tarihi yineleniyor.")
    meta=[*KEYS,"horizon","split","target_start_date","target_end_date","label_available_at",
          *[f"cv_fold_{i}" for i in (1,2,3)],"target_observation_count","target_coverage_ratio"]
    meta += [c for c in target_cols if c.startswith(("full_six_month_","baseline_"))]
    quality_fields=["complete_archive_target"]
    if resolution=="monthly":quality_fields+=["target_observed_sections","all_horizons_main_eligible"]
    if resolution=="weekly" and all_horizons:quality_fields+=[f"all_horizons_ge_{minimum or policy['minimum_days']}"]
    cols=list(dict.fromkeys([*meta,*quality_fields,*spec["training_Y"],*from_target,member,
                            *[c for c in ("product_name","unit",spec["derived_evaluation_Y"]) if c in target_cols]]))
    for batch in target_file.iter_batches(batch_size=batch_size,columns=cols):
        f=batch.to_pandas()
        cond=f[member].eq(split)
        if fit_for:
            cut=ft[fit_for]
            cond=f[member].isin(cut["fit_memberships"]) & f.label_available_at.le(pd.Timestamp(cut["model_fit_date"]))
        cond &= f[spec["training_Y"]].notna().all(axis=1)
        if resolution=="weekly":
            n=minimum or policy["minimum_days"]
            cond &= f.complete_archive_target & (f[f"all_horizons_ge_{n}"] if all_horizons else f.target_observation_count.ge(n))
        elif resolution=="monthly":
            ratio=min_coverage or policy["minimum_calendar_ratio"]
            days=(f.target_end_date-f.target_start_date).dt.days+1
            cond &= f.complete_archive_target & f.target_observation_count.ge(np.ceil(days*ratio)) & f.target_observed_sections.ge(policy["minimum_sections"])
            if full_six_months:
                if ratio!=policy["minimum_calendar_ratio"]:raise ValueError("Tam altı ay ana gözlem eşiğini kullanır.")
                cond &= f.all_horizons_main_eligible
        f=f.loc[cond].reset_index(drop=True)
        if f.empty:continue
        idx=pd.MultiIndex.from_frame(f[KEYS])
        indices=hist.index.get_indexer(idx)
        if (indices<0).any():raise ValueError("Tahmin anahtarı geçmiş tablosunda yok.")
        past=hist.take(indices).reset_index(drop=True)
        payload={c:f[c] if c in f else past[c] for c in spec["base_X"] if c not in virtual}
        if resolution=="daily":
            payload["origin_month"]=f.reference_date.dt.month
            payload["origin_day_of_week"]=f.reference_date.dt.dayofweek
            for kind in ("min","max","mid"):f[f"baseline_recent_{kind}"]=past[f"last_{kind}_price"]
        if ext is not None:
            d=ext.index.get_indexer(f.reference_date)
            if (d<0).any():raise ValueError("Dış etken tarih anahtarı yok.")
            ext_values=ext.take(d).reset_index(drop=True)
            payload.update({c:ext_values[c] for c in extcols})
        for c in ("product_name","unit"):
            if c not in f:f[c]=past[c]
        f["forecast_origin"]=f.reference_date
        f["target_available_at"]=f.label_available_at
        if fit_for:f["model_fit_cutoff"]=pd.Timestamp(ft[fit_for]["model_fit_date"])
        assert not f[KEYS+["horizon"]].duplicated().any()
        X=pd.DataFrame(payload,columns=features)
        if set(payload)!=set(features) or len(X)!=len(f):raise ValueError("Eksik model girdisi veya yanlış satır eşleşmesi.")
        yield X,f[y],f.drop(columns=[c for c in features+spec["training_Y"] if c in f and c not in ("horizon","series_id")])
