"""Verify frozen recipes, reconstruct approved historical coverage and join existing features."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import io

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
PROJECT=next((p for p in HERE.parents if (p/"common/training").is_dir()),
             Path(__file__).resolve().parents[2])
E0=PROJECT/"classification/e0_resul_v17"
sys.path[:0]=[str(PROJECT/"classification/scripts"),str(E0)]
from audit import totals, windows, sections, DAY, START, END, SOURCE, ARCHIVE, KEY
import run_improvement_v2 as v2
from common.training.hyperparameters import settings, profiles
from common.splitting.temporal import validate_windows

TASKS={"daily":"short_term","weekly":"weekly","monthly":"monthly"}
ARCHIVE_DATA={"daily":"7day","weekly":"4week","monthly":"6month"}
CUTOFF="2026-10-27"


def freeze():
    p=PROJECT/"reports/classification_v2/gelistirme_adaylari.json"
    v2.require(v2.sha(p)==p.with_suffix(".sha256").read_text(encoding="utf-8").split()[0],"V2 aday manifesti")
    report=v2.read(p)
    state=v2.read(PROJECT/"classification/runs/v2/status.json")
    v2.require(state["status"] in ("COMPLETED","COMPLETED_WITH_SKIPS"),"V2 süreci hâlâ tamamlanmamış")
    v2.require(not v2.same_process(v2.read(PROJECT/"classification/runs/v2/process.json")),"V2 süreci hâlâ aktif")
    dates=v2.read(SOURCE/"fit_config.json")
    split=v2.read(SOURCE/"split_config.json")
    audit=v2.read(E0/"audit.json")
    guards=v2.read(E0/"protected_before.json")
    for q in [p,p.with_suffix(".sha256"), SOURCE/"split_config.json",SOURCE/"fit_config.json",
              E0/"audit.json",E0/"integration.json",E0/"source_archive"/audit["zip"]["name"],
              PROJECT/"configs/model_hyperparameters.json",
              PROJECT/"reports/classification_e0/summary.json",
              PROJECT/"reports/classification_v2/SINIFLANDIRMA_V2_IYILESTIRME_RAPORU.md"]:
        guards[str(q)]=v2.sha(q)
    v2.require(v2.sha(ARCHIVE)==audit["zip"]["sha256"],"Resul orijinal arşiv SHA-256")
    for r in TASKS:
        q=v2.data_file(r)
        h=v2.read(E0/"integration.json")[r]["sha256"]
        v2.require(v2.sha(q)==h,"E0 geliştirme veri seti")
        guards[str(q)]=h
    result={}
    for res in TASKS:
        entry=report["candidates"][res]
        original=entry["recipe"]
        algo="logistic" if res=="monthly" else "catboost"
        ver="V2" if res=="weekly" else "E0"
        v2.require((entry["version"],original["algorithm"])==(ver,algo),"Aday sürümü/algoritması")
        for f in entry["package_hashes"]:
            file=Path(f["path"])
            v2.require(v2.sha(file)==f["sha256"],"Dondurulan aday dosya hash")
            guards[str(file)]=f["sha256"]
        schema=v2.schema_for(res)
        v2.require(list(schema.features)==original["feature_allowlist"],"Dondurulan özellikler")
        cfg=settings("classification",algo)
        if ver=="E0":
            meta=v2.read(Path(original["packages"][0])/"metadata.json")
            v2.require(meta["configuration"]==cfg,"E0 eğitim tarifi ve ortak profil")
            mode="none"
            fitted=meta["effective_model_parameters"]
        else:
            spec=original["spec"]
            v2.require(not spec["fx"] and spec["class_weight"]=="soft" and spec["name"]=="tuning-2","Haftalık V2 kesin tarif")
            cfg["model_params"]|=spec["params"]
            mode=spec["class_weight"]
            fitted=original["validation_fit"]["parameters"]
        compare={k:v for k,v in cfg["model_params"].items() if k!="iterations"}
        v2.require(all(fitted[k]==v for k,v in compare.items()),"Nihai parametre eşleşmesi")
        v2.require(original["weights"]==[1,1,1] and not original.get("alpha"),"Dondurulan karar/ensemble")
        result[res]={"resolution":res,"folder":TASKS[res],"version":ver,"algorithm":algo,"profile":cfg,
                     "weights":original["weights"],"class_weight":mode,"class_order":[0,1,2],
                     "classes":{"0":"Düşüş","1":"Yatay","2":"Artış"},"threshold":audit["tasks"][res]["threshold"],
                     "feature_schema":asdict(schema),"feature_allowlist":list(schema.features),"data_version":"Resul-v17 / Burak-v17.1",
                     "data_snapshot":"2026-10-26","horizons":None if res=="daily" else list(range(1,5 if res=="weekly" else 7)),
                     "periods":split["sections"][res],"evaluation_fit_date":dates[res]["test_refit"]["model_fit_date"],
                     "deployment_fit_date":CUTOFF,"early_stopping":profiles()["early_stopping"] if algo=="catboost" else None,
                     "early_membership":"horizon" if res=="monthly" else "full","external_features":[],"ensemble":None,
                     "cv_f1":original["cv_mean"],"dev":original["validation"],"selection_reason":original["reason"],
                     "source_candidates_sha256":v2.sha(p)}
    mods=[n for n,h in guards.items() if not Path(n).is_file() or v2.sha(Path(n))!=h]
    v2.require(not mods,"Korumalı önceki kayıt farklı: "+str(mods))
    bg=v2.read(PROJECT/"regression/models/final_regression/manifest.json")
    for item in bg["standards"]:
        v2.require(v2.sha(Path(item["model"]))==item["sha256"],"Nihai regresyon model hash")
    return {"recipes":result,"recipe_sha256":{r:v2.token(x) for r,x in result.items()},"protected":guards,
            "fit_plan":[f"{role}/{r}" for role in ("evaluation","deployment") for r in TASKS]}


def data_core(res, recipe):
    clean=pd.read_parquet(SOURCE/"clean_hal_daily.parquet",columns=["date","series_id","min_price","max_price"])
    series=pd.Index(clean.series_id.unique())
    price,count=totals(clean,series)
    hkey=KEY+["horizon"]
    fields=hkey+["category","reference_start_date","reference_end_date","target_start_date","target_end_date","label_available_at",
                 "reference_observation_count","target_observation_count","reference_mid_price_mean","target_mid_price_mean"]
    y=f'direction_label_pct{recipe["threshold"]}'
    with ZipFile(ARCHIVE) as z:
        n=next(n for n in z.namelist() if n.endswith(f"/classification_{ARCHIVE_DATA[res]}_dataset.parquet"))
        raw=pd.read_parquet(io.BytesIO(z.read(n)),columns=[*fields,y])
    res_parent="monthly" if res=="monthly" else "weekly"
    can=pd.read_parquet(SOURCE/f"classification_shared_{res_parent}.parquet",
                        columns=hkey+["category","target_start_date","target_end_date","label_available_at"])
    if res=="daily":
        can=can[can.horizon.eq(1)]
    pd.testing.assert_frame_equal(raw[list(can.columns)].reset_index(drop=True),can.reset_index(drop=True),check_dtype=False)
    del can
    v2.require(not raw.duplicated(hkey).any(),"Yinelenen hedef anahtarı")
    origin=raw.reference_date
    rb=origin-(pd.offsets.MonthBegin(1) if res=="monthly" else 7*DAY)
    re=origin-DAY
    tb,te=raw.target_start_date,raw.target_end_date
    v2.require(raw.reference_start_date.eq(rb).all() and raw.reference_end_date.eq(re).all() and
               raw.label_available_at.eq(te+DAY).all(),"Referans ve hedef erişim penceresi")
    ids=series.get_indexer(raw.series_id)
    v2.require((ids>=0).all(),"Ürün serisi eşleşmedi")
    rs,rc=windows(price,ids,rb,re),windows(count,ids,rb,re)
    ts,tc=windows(price,ids,tb,te),windows(count,ids,tb,te)
    if res=="monthly":
        eligible=(rc>=np.ceil(.4*((re-rb).dt.days+1))) & (tc>=np.ceil(.4*((te-tb).dt.days+1)))
        eligible &= (sections(count,ids,rb,re)>=3) & (sections(count,ids,tb,te)>=3) & rb.ge(START)
    else:
        eligible=rc>=4
        for h in range(1,5 if res=="weekly" else 2):
            eligible &= windows(count,ids,origin+(7*h-6)*DAY,origin+7*h*DAY)>=4
    full_start,full_end=(origin+DAY,origin+28*DAY) if res=="weekly" else (tb,te)
    part=np.select([full_start.ge(lo)&full_end.le(hi) for _,lo,hi in recipe["periods"]] ,[1,2,3],default=0)
    audit_rows=part>0
    v2.require(((raw.reference_observation_count.fillna(0).to_numpy()==rc)&
                (raw.target_observation_count.fillna(0).to_numpy()==tc))[audit_rows].all(),"Ham gerçek gözlem sayısı")
    for col, total, n in [("reference_mid_price_mean",rs,rc),("target_mid_price_mean",ts,tc)]:
        means=np.divide(total,n*200,out=np.zeros(len(raw)),where=n>0)
        check=audit_rows&raw[col].notna()
        v2.require(np.isclose(means[check],raw.loc[check,col],rtol=1e-6,atol=1e-5).all(),"Orta fiyat doğrulaması "+col)
    label=raw[y]
    denominator=rs*tc
    diff=100*(ts*rc-denominator)
    thresh=recipe["threshold"]
    exact=np.select([diff< -thresh*denominator,diff>thresh*denominator],[0,2],default=1)
    allowed=eligible & audit_rows
    v2.require(not (allowed & (label.isna() | label.ne(exact) | (rs<=0) | (ts<=0))).any(),"Uygun satırın sınıflandırma etiketi")
    use=allowed
    f=raw.loc[use,hkey+["category","target_start_date","target_end_date","label_available_at",y]].rename(columns={y:"label"})
    f["label"]=f.label.astype("int8")
    f["partition"]=part[use].astype("int8")
    if res=="daily":
        f.drop(columns="horizon",inplace=True)
    schema=v2.schema_for(res)
    validate_windows(f,schema)
    elig_test=f.partition.eq(3)
    hist_cut=recipe["evaluation_fit_date"]
    v2.require(str(f.loc[elig_test,"reference_date"].min().date())==hist_cut,"En erken fiilî tarihsel başlangıç")
    f["evaluation_train"]=(~elig_test) & f.label_available_at.le(hist_cut)
    f["deployment_train"]=f.label_available_at.le(recipe["deployment_fit_date"])
    v2.require(f.loc[f.evaluation_train,"reference_date"].lt(hist_cut).all() and
               not (f.evaluation_train & elig_test).any(),"Tarihsel fit etiketi sınırı")
    v2.require(f.deployment_train.all() and f.target_end_date.le("2026-10-26").all(),"Deployment etiket erişimi")
    for m in (f.evaluation_train,f.deployment_train,elig_test):
        v2.require(set(f.loc[m,"label"])=={0,1,2},"Üç sınıf kapsamı")
    # Confirm that the original development evaluation rows map unchanged into the extended archive.
    cols=[*schema.primary_key,"label","target_start_date","target_end_date"]
    dev=pd.read_parquet(v2.data_file(res),columns=[*cols,"final_validation"])
    original=dev.loc[dev.final_validation.ne(0),cols].sort_values(list(schema.primary_key)).reset_index(drop=True)
    actual=f.merge(original[list(schema.primary_key)],on=list(schema.primary_key),validate="one_to_one")
    pd.testing.assert_frame_equal(actual[cols].sort_values(list(schema.primary_key)).reset_index(drop=True),original,check_dtype=False)
    summary={"nominal_test_keys":int((part==3).sum()),"valid_test_keys":int(elig_test.sum()),
             "evaluation_train":int(f.evaluation_train.sum()),"deployment_train":int(f.deployment_train.sum()),
             "inaccessible_development":int((~elig_test&~f.evaluation_train).sum()),
             "month_full_six_separate":None}
    if res=="monthly":
        tab=f.loc[elig_test].groupby(KEY,observed=True).horizon.nunique()
        summary["month_full_six_separate"]=int(tab.eq(6).sum())*6
    return f,summary



def assemble(res, recipe):
    f, summary = data_core(res, recipe)
    daily = res == "daily"
    weekly_history = res != "monthly"
    res_parent = "weekly" if weekly_history else "monthly"
    common = SOURCE / f"common_{res_parent}_features.parquet"
    regression = SOURCE / ("weekly_4h" if weekly_history else "monthly_6h")
    regression = regression.with_name(regression.name + "_regression_dataset.parquet")
    features = recipe["feature_allowlist"]
    common_names = set(pq.ParquetFile(common).schema.names)
    from_common = [col for col in features if col in common_names and col not in f]
    target_features = [col for col in features if col not in common_names and col != "horizon"]
    past = pd.read_parquet(common, columns=KEY + from_common + (["last_price_date"] if weekly_history else ["reference_month"]))
    f = f.merge(past, on=KEY, how="left", validate="many_to_one", indicator=True)
    assert f._merge.eq("both").all()
    f.drop(columns="_merge", inplace=True)
    del past
    if weekly_history:
        assert (f.last_price_date.isna() | (f.last_price_date < f.reference_date)).all()
        f.drop(columns="last_price_date", inplace=True)
        checks = {"seasonal_source_period_end": ["baseline_seasonal_min", "baseline_seasonal_max", "baseline_seasonal_mid"]}
    else:
        assert (pd.to_datetime(f.reference_month).dt.to_period("M") == (f.reference_date - DAY).dt.to_period("M")).all()
        f.drop(columns="reference_month", inplace=True)
        checks = {f"seasonal_source_{y}y_end": [f"{p}_target_month_{y}y_ago" for p in ("min", "max", "mid")]
                  for y in (1, 2)}
    key = KEY + ([] if daily else ["horizon"])
    columns = list(dict.fromkeys([*KEY, "horizon", *target_features, *checks, "target_start_date", "target_end_date"]))
    derived = pd.read_parquet(regression, columns=columns)
    if daily:
        derived = derived[derived.horizon.eq(1)].drop(columns="horizon")
    derived.rename(columns={"target_start_date": "reg_start", "target_end_date": "reg_end"}, inplace=True)
    f = f.merge(derived, on=key, how="left", validate="one_to_one", indicator=True)
    assert f._merge.eq("both").all() and f.reg_start.eq(f.target_start_date).all() and f.reg_end.eq(f.target_end_date).all()
    f.drop(columns=["_merge", "reg_start", "reg_end"], inplace=True)
    del derived
    for source, payload in checks.items():
        assert (f[source].isna() | (f[source] < f.reference_date)).all()
        assert f.loc[f[payload].notna().any(axis=1), source].notna().all()
    f.drop(columns=list(checks), inplace=True)
    definitions = dict(target_month_number=("month", f.target_start_date.dt.month),
                       target_weekday=("weekday", f.target_start_date.dt.dayofweek),
                       target_iso_week=("iso_week", f.target_start_date.dt.isocalendar().week),
                       target_year=("year", f.target_start_date.dt.year))
    for field, (_, expected) in definitions.items():
        assert f[field].eq(expected).all(), field
    numeric = [c for c in features if c not in ("series_id", "category")]
    changes = 0
    for c in numeric:
        original = f[c].to_numpy(dtype=float)
        assert not np.isinf(original).any(), c
        compact = original.astype("float32")
        assert np.allclose(original, compact, rtol=1e-6, atol=1e-8, equal_nan=True), c
        changes += int(np.count_nonzero(np.isfinite(original) & (original != compact)))
        f[c] = compact
    assert len(f) == summary["deployment_train"] and not f.duplicated(key).any()

    return f, summary
