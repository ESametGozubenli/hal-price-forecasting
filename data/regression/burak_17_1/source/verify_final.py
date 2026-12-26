"""Run contract acceptance checks with the loader from the generated folder."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from prepare_final import DAY,KEY,NAMES,V17_SHA,cv_members,dump,quality,read,sha


def exact_check(out,previous):
    manifest=read(out/"integration_manifest.json")
    assert sha(out/"load_model_data.py")==manifest["loader_sha256"]
    assert sha(out/"data_dictionary.md")==manifest["dictionary_sha256"]
    clean=pd.read_parquet(out/"clean_hal_daily.parquet")
    assert (len(clean),clean.series_id.nunique(),clean.product_id.nunique())==(307481,231,220)
    assert clean.date.min()==pd.Timestamp("2016-01-04") and clean.date.max()==pd.Timestamp("2026-10-26")
    assert not clean.duplicated(["series_id","date"]).any()
    assert clean.unit.eq("kg").all() and set(clean.category)=={"Sebze","Meyve","İthal Ürünler"}
    assert ((clean.min_price>0)&(clean.max_price>=clean.min_price)).all()
    np.testing.assert_allclose(clean.mid_price,(clean.min_price+clean.max_price)/2,rtol=1e-10,atol=1e-8)
    if previous:
        with ZipFile(previous) as z:
            with z.open("clean_hal_daily.parquet") as f:
                assert sha(out/"clean_hal_daily.parquet")==hashlib.file_digest(f,"sha256").hexdigest()
            for file in ["common_daily_features.parquet","common_weekly_features.parquet","classification_reference_7d.parquet",
                         "legacy_first_7d_weekly_summary.parquet",*[f"external_{r}.parquet" for r in NAMES]]:
                with z.open(file) as f:assert sha(out/file)==hashlib.file_digest(f,"sha256").hexdigest()
    cfg=read(out/"split_config.json")
    schema=read(out/"feature_schema.json")["resolutions"]
    fit=read(out/"fit_config.json")
    assert cfg["quality"]["monthly"]["alternative_ratios"]==[.3,.5,.6]
    assert cfg["window_membership"]["monthly"]=="per_horizon"
    history=pd.read_parquet(out/"common_monthly_features.parquet")
    ref=history.reference_date.dt.to_period("M")-1
    assert np.array_equal(history.reference_month,ref.astype(str))
    assert np.array_equal(history.reference_month_sin,np.sin(2*np.pi*(ref.dt.month-1)/12))
    assert np.array_equal(history.origin_year,history.reference_date.dt.year)
    assert history.reference_date.min()==pd.Timestamp("2016-03-01")
    assert "origin_month" not in schema["monthly"]["base_X"] and "reference_month_sin" in schema["monthly"]["base_X"]
    group={k:x.set_index("date").sort_index() for k,x in clean.groupby("series_id")}
    first=pd.read_parquet(out/"classification_shared_first_7d.parquet")
    assert len(first)==796221 and first.valid_target_count.max()<7
    assert first.target_week_start.eq(first.reference_date+DAY).all()
    assert first.target_week_end.eq(first.reference_date+7*DAY).all()
    nom=cv_members(first.copy(),cfg,"daily",first7=True)
    assert all(first[f"cv_fold_{i}"].equals(nom[f"cv_fold_{i}"]) for i in (1,2,3))
    refs=pd.read_parquet(out/"classification_reference_7d.parquet")
    assert len(refs)==800574 and not refs.duplicated(KEY).any()
    for t in refs.sample(400,random_state=19).itertuples():
        x=group[t.series_id].loc[t.reference_date-7*DAY:t.reference_date-DAY].mid_price
        np.testing.assert_allclose(t.reference_period_mid_mean,x.mean())
        assert len(x)==t.reference_observation_count
    monthly_ref=pd.read_parquet(out/"classification_shared_monthly.parquet")
    assert monthly_ref.reference_main_eligible.eq(monthly_ref.reference_available &
               monthly_ref.reference_calendar_coverage.ge(.4)&monthly_ref.reference_observed_sections.ge(3)).all()
    verification=[]
    for r,file in NAMES.items():
        spec=schema[r]
        sy=spec["training_Y"]
        cols=list(dict.fromkeys([*KEY,"horizon","split","complete_archive_target","target_start_date","target_end_date",
                                 "label_available_at","target_observation_count",*sy,spec["derived_evaluation_Y"],
                                 *[f"cv_fold_{i}" for i in (1,2,3)],
                                 *({"monthly":["target_observed_sections","all_horizons_main_eligible","full_six_month_split"],
                                    "weekly":["all_horizons_ge_4"]}.get(r,[]))]))
        df=pd.read_parquet(out/file,columns=cols)
        assert not df.duplicated(KEY+["horizon"]).any()
        assert df.label_available_at.eq(df.target_end_date+DAY).all()
        assert df.horizon.between(1,{"daily":7,"weekly":4,"monthly":6}[r]).all()
        observed=df[sy].notna().all(axis=1)
        assert ((df.loc[observed,sy[0]]>0)&df.loc[observed,sy[1]].ge(df.loc[observed,sy[0]])).all()
        np.testing.assert_allclose(df[spec["derived_evaluation_Y"]],df[sy].mean(axis=1),rtol=1e-10,atol=1e-8)
        if previous:
            with ZipFile(previous) as z:
                from io import BytesIO
                keep=[*KEY,"horizon",*sy,spec["derived_evaluation_Y"]]
                prior=pd.read_parquet(BytesIO(z.read(file)),columns=keep)
            pd.testing.assert_frame_equal(df[keep],prior,rtol=1e-10,atol=1e-8)
        if r=="monthly":
            dm=df.reference_date.dt.to_period("M")+df.horizon-1
            assert df.target_start_date.eq(dm.dt.start_time).all()
            assert df.target_end_date.eq(dm.dt.end_time.dt.normalize()).all()
            assert (df.target_end_date-df.target_start_date).dt.days.add(1).isin([28,29,30,31]).all()
            assert not (df["split"].ne("")&df.target_start_date.isin(pd.to_datetime(["2016-01-01","2026-10-01"]))).any()
        else:
            width=1 if r=="daily" else 7
            assert df.target_start_date.eq(df.reference_date+((df.horizon-1)*width+1)*DAY).all()
            assert df.target_end_date.eq(df.reference_date+df.horizon*width*DAY).all()
        nom=cv_members(df.copy(),cfg,r)
        assert all(df[f"cv_fold_{i}"].equals(nom[f"cv_fold_{i}"]) for i in (1,2,3))
        from prepare_final import RANGES
        start=df.reference_date+DAY if r in RANGES else df.target_start_date
        end=df.reference_date+RANGES[r]*DAY if r in RANGES else df.target_end_date
        for part,a,b in cfg["sections"][r]:
            assert df["split"].eq(part).equals(start.ge(a)&end.le(b))
        good=quality(df,cfg,r)&observed
        for row in df[df.complete_archive_target].sample(800,random_state=15).itertuples(index=False):
            x=group[row.series_id].loc[row.target_start_date:row.target_end_date]
            assert len(x)==row.target_observation_count
            np.testing.assert_allclose([getattr(row,c) for c in sy],x[["min_price","max_price"]].mean(),rtol=1e-10,atol=1e-8)
            if r=="monthly":assert row.target_observed_sections==len({(i-1)//7 for i in x.index.day})
        past=pd.read_parquet(out/spec["history_file"])
        assert not past.duplicated(KEY).any()
        assert (past.last_price_date+DAY).le(past.reference_date).all()
        for t in past.sample(150,random_state=13).itertuples(index=False):
            observed_past=group[t.series_id].loc[:t.reference_date-DAY].mid_price
            assert t.last_price_date==observed_past.index[-1]
            if r!="monthly":
                for n in (7,14,30):
                    w=observed_past.loc[t.reference_date-n*DAY:]
                    np.testing.assert_allclose(getattr(t,f"mid_rolling_mean_{n}d"),w.mean(),atol=1e-8)
                    np.testing.assert_allclose(getattr(t,f"mid_rolling_std_{n}d"),w.std(ddof=0),atol=2e-4)
                    np.testing.assert_allclose(getattr(t,f"mid_lag_{n}d"),observed_past.get(t.reference_date-n*DAY,np.nan),atol=1e-8)
        del past
        ext=pd.read_parquet(out/f"external_{r}.parquet")
        for c in ("fx_available_date","diesel_available_date"):
            dt=pd.to_datetime(ext[c])
            assert dt.dropna().le(ext.loc[dt.notna(),"reference_date"]).all()
        for stage,k in fit[r].items():
            part="test" if stage=="test_refit" else "validation"
            eligible=df[k["membership_column"]].eq(part)&good
            cutoff=pd.Timestamp(k["model_fit_date"])
            assert eligible.any() and df.loc[eligible,"reference_date"].min()==cutoff
            eligible_fit=df[k["membership_column"]].isin(k["fit_memberships"])&good&df.label_available_at.le(cutoff)
            assert df.loc[eligible_fit,"reference_date"].le(cutoff).all()
        if r=="monthly":
            x=df[(df.reference_date==pd.Timestamp("2024-05-01"))&df.horizon.eq(6)&good]
            assert len(x)>0 and x["split"].eq("validation").all()
            assert fit[r]["final_validation"]["model_fit_date"]=="2024-05-01"
        verification.append(dict(resolution=r,rows=len(df),unique=True,independent_target_sample=800,
                                 reference_sample=150,old_targets_match=bool(previous)))
    assert pd.read_csv(out/"sensitivity_report.csv")["split"].isin(["train","validation"]).all()
    return verification


def loader_audit(out,exhaustive=False):
    spec=importlib.util.spec_from_file_location("generated_hal_loader",out/"load_model_data.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.VERSION=="17.1"
    schema=read(out/"feature_schema.json")["resolutions"]
    cfg=read(out/"split_config.json")
    fit=read(out/"fit_config.json")
    result=[]
    runs=[("main_train",{"split":"train"}),("validation",{"split":"validation"}),
          ("refit",{"split":"train","fit_for":"test_refit"}),("test",{"split":"test"}),
          *[(f"cv_{i}_{s}",{"split":s,"fold":i}) for i in (1,2,3) for s in ("train","validation")]]
    for r in NAMES:
        contract=schema[r]
        qc=[*KEY,"horizon","split","label_available_at","target_start_date","target_end_date","complete_archive_target",
            "target_observation_count",*contract["training_Y"],*[f"cv_fold_{i}" for i in (1,2,3)]]
        if r=="monthly":qc+=["target_observed_sections","full_six_month_split","all_horizons_main_eligible"]
        base=pd.read_parquet(out/NAMES[r],columns=qc)
        ok=quality(base,cfg,r)&base[contract["training_Y"]].notna().all(axis=1)
        for run,opts in runs+([("full_6",{"split":"validation","full_six_months":True})] if r=="monthly" else []):
            part=opts["split"]
            fold=opts.get("fold")
            member=f"cv_fold_{fold}" if fold else "split"
            cutoff=None
            cond=base[member].eq(part)&ok
            if part=="train":
                k=fit[r][opts.get("fit_for",f"cv_fold_{fold}" if fold else "final_validation")]
                cutoff=pd.Timestamp(k["model_fit_date"])
                cond=base[member].isin(k["fit_memberships"])&ok&base.label_available_at.le(cutoff)
            if run=="full_6":
                cond=base.full_six_month_split.eq(part)&ok&base.all_horizons_main_eligible
            expect=base.loc[cond].reset_index(drop=True)
            for e in ("E0","E1","E2","E3"):
                allowed=contract["base_X"]+contract["experiments"][e]["external_X"]
                assert not set(allowed)&set(contract["split_and_quality_fields"]+contract["training_Y"])
                external_cols=contract["experiments"][e]["external_X"]
                t=perf_counter()
                n=0
                complete=exhaustive or r=="monthly" or run=="validation"
                missing=0
                maxmem=0
                dtypes={}
                for x,y,m in mod.model_batches(out,r,e,batch_size=64000,**opts):
                    assert len(x)==len(y)==len(m)>0 and list(x)==allowed and list(y)==contract["training_Y"]
                    assert list(x.index)==list(y.index)==list(m.index)
                    span=expect.iloc[n:n+len(m)].reset_index(drop=True)
                    pd.testing.assert_frame_equal(m[KEY+["horizon"]],span[KEY+["horizon"]])
                    np.testing.assert_allclose(y,span[contract["training_Y"]],rtol=1e-10,atol=1e-8)
                    if cutoff is not None:assert m.target_available_at.le(cutoff).all()
                    assert m.forecast_origin.equals(m.reference_date)
                    assert not m[KEY+["horizon"]].duplicated().any()
                    maxmem=max(maxmem,int(x.memory_usage(deep=True).sum()))
                    dtypes=x.dtypes.astype(str).value_counts().to_dict()
                    missing+=int(x[external_cols].isna().sum().sum())
                    n+=len(x)
                    if not complete:break
                assert (n==len(expect) if complete else 0<n<=len(expect))
                result.append(dict(resolution=r,route=run,experiment=e,expected_rows=len(expect),
                    X_loaded_rows=n,Y_loaded_rows=n,metadata_loaded_rows=n,full_scan=complete,features=len(allowed),
                    loaded_features=len(allowed),missing_allowed=0,forbidden=0,bad_targets=0,late_accepted=0,
                    bad_quality_accepted=0,duplicate_accepted=0,external_na_cells_in_loaded_rows=missing,
                    peak_batch_X_bytes=maxmem,seconds=round(perf_counter()-t,3),dtypes=json.dumps(dtypes)))
        for target in ("min","max"):
            x,y,m=next(mod.model_batches(out,r,"E0",split="validation",target=target))
            assert y.shape[1]==1
        for e in ("E4","E5","E6","E7","E8","E9"):
            try:next(mod.model_batches(out,r,e))
            except ValueError:pass
            else:raise AssertionError(e)
        mod.history_index.cache_clear()
        print(r,"kontroller tamam",flush=True)
    x,y,m=next(mod.model_batches(out,"monthly","E2",split="validation",target="min"))
    x,y,m=next(mod.model_batches(out,"weekly","E3",fold=1,target="max"))
    x,y,m=next(mod.model_batches(out,"daily","E0",split="test",target="min"))
    pd.DataFrame(result).to_csv(out/"loader_audit.csv",index=False)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--exhaustive",action="store_true")
    args=p.parse_args()
    exact=exact_check(args.out,args.previous)
    paths=loader_audit(args.out,args.exhaustive)
    dump(args.out/"verification.json",dict(status="passed",table_checks=exact,loader_paths=len(paths),
         full_scans=sum(x["full_scan"] for x in paths),critical_failures=0,model_training=False))
