"""Read-only model inventory and as-of feature assembly for the frozen HAL snapshot."""
from functools import lru_cache
import hashlib
import os
import json
from pathlib import Path
import sys
import importlib
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
try:
    from .fx_snapshot import daily_fx
except ImportError:
    from fx_snapshot import daily_fx
try:
    from .integration_history import for_series, weekly_history, monthly_inference
    from .inference_snapshot import selected, fx_at
except ImportError:
    from integration_history import for_series, weekly_history, monthly_inference
    from inference_snapshot import selected, fx_at

ROOT=Path(os.environ.get("HAL_INTEGRATION_ROOT",Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0,str(ROOT))
SOURCE=ROOT/"data/regression/burak_17_1/source"
ARCHIVE_END=pd.Timestamp("2026-10-26")
snapshot=selected(ROOT)
SNAPSHOT=pd.Timestamp(snapshot[1]["hal_end"]) if snapshot else ARCHIVE_END
ARCHIVE_START=pd.Timestamp(snapshot[1]["hal_start"]) if snapshot else pd.Timestamp("2016-01-04")
DAY=pd.Timedelta(np.timedelta64(1,"D"))
KEY=["series_id","reference_date"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@lru_cache(maxsize=1)
def inventory():
    result={}
    reg=read(ROOT/"regression/models/final_regression/manifest.json")
    for m in reg["standards"]:
        k=m["task"].replace("-minimum","_min").replace("-maximum","_max")
        p=Path(m["model"])
        result[k]=entry(k,p,"regression",m["sha256"],m["algorithm"])
    cls=read(ROOT/"classification/models/final_classification/manifest.json")["tasks"]
    for r,item in cls.items():
        k={"daily":"short_term_direction","weekly":"weekly_direction","monthly":"monthly_direction"}[r]
        m=item["packages"]["deployment"]
        result[k]=entry(k,Path(m["pipeline"]),"classification",m["sha256"],item["algorithm"])
    return result


def entry(k,p,kind,digest,algo):
    suffix=list(p.parts)
    ix=next(i for i,x in enumerate(suffix) if x in ("regression","classification"))
    p=ROOT.joinpath(*suffix[ix:])
    if sha(p)!=digest:
        raise ValueError(f"{k}: SHA-256")
    meta=read(p.parent/"metadata.json")
    schema=read(p.parent/"feature_schema.json")
    if meta.get("purpose",meta.get("role"))!="deployment":
        raise ValueError(f"{k}: deployment rolü")
    return dict(id=k,kind=kind,path=p.relative_to(ROOT).as_posix(),sha256=digest,bytes=p.stat().st_size if p.is_file() else None,
                algorithm=algo,role="DEPLOYMENT",metadata=meta,schema=schema)


def load_model(item):
    return _load_model(item["path"],item["sha256"],item["kind"])


@lru_cache(maxsize=12)
def _load_model(path,digest,kind):
    p=ROOT/path
    if sha(p)!=digest:
        raise ValueError("Model bütünlüğü")
    if kind=="regression":
        for name,digest in read(p.parent/"SHA256.json").items():
            if sha(p.parent/name)!=digest:
                raise ValueError(f"Paket bütünlüğü {name}")
        sys.path.insert(0,str(p.parent))
        try:
            return joblib.load(p)
        finally:
            sys.path.pop(0)
    return joblib.load(p)


@lru_cache(maxsize=1)
def catalog():
    stored=(snapshot[0]/"product_catalog.parquet" if snapshot else ROOT/"data/integration/product_catalog.parquet")
    if stored.is_file():
        return pd.read_parquet(stored).set_index("series_id",verify_integrity=True)
    clean=pd.read_csv(ROOT/"data/common/hal_fiyatlari_clean.csv",parse_dates=["date"])
    identity=["series_id","product_id","product_name","category","unit"]
    labels=clean[identity].drop_duplicates()
    if not labels.series_id.is_unique or not clean.unit.eq("kg").all():
        raise ValueError("HAL seri kimliği")
    g=clean.groupby("series_id").date.agg(first_observation_date="min",last_observation_date="max",
                                        observed_record_count="size",observed_day_count="nunique")
    cluster=pd.read_csv(ROOT/"clustering/results/final/product_clusters.csv")
    columns=["series_id","cluster_id","cluster_short_name","feature_window_start","feature_window_end"]
    out=labels.merge(g,on="series_id",validate="one_to_one").merge(cluster[columns],on="series_id",how="left",validate="one_to_one")
    out=out.rename(columns={"cluster_short_name":"cluster_label"})
    out["cluster_available"]=out.cluster_id.notna()
    out["data_snapshot_date"]=clean.date.max()
    return out.set_index("series_id",verify_integrity=True)


def list_products(category=None):
    f=catalog()
    return (f if category is None else f[f.category.eq(category)]).reset_index().copy()


def get_product(series_id):
    return {"series_id":series_id,**catalog().loc[series_id].to_dict()} if series_id in catalog().index else None


def get_cluster_metadata(series_id):
    row=get_product(series_id)
    if row is None:
        return {"status":"UNKNOWN_SERIES"}
    if not row["cluster_available"]:
        return {"status":"CLUSTER_NOT_AVAILABLE"}
    return {"status":"AVAILABLE",**{k:row[k] for k in ("cluster_id","cluster_label","feature_window_start","feature_window_end")}}


@lru_cache(maxsize=1024)
def partition(path,series,origin):
    return pd.read_parquet(path,filters=[("series_id","=",series),("reference_date","=",origin)])


@lru_cache(maxsize=3)
def fx_table(res):
    allow=read(ROOT/"configs/external_fx/feature_allowlist.json")[f"{res}-maximum"]
    f=SOURCE/f"external_{res}.parquet"
    if sha(f)!=allow["parquet_sha256"]:
        raise ValueError("Kur kaynağı SHA-256")
    fields=list(allow["external_features"])
    table=pd.read_parquet(f,columns=["reference_date","fx_available_date","fx_observation_date",*fields])
    for c in ("reference_date","fx_available_date","fx_observation_date"):
        table[c]=pd.to_datetime(table[c])
    if not ((table.fx_available_date<=table.reference_date)&table.fx_available_date.eq(table.fx_observation_date+DAY)).all():
        raise ValueError("Kur erişim tarihi")
    return table.set_index("reference_date",verify_integrity=True)


@lru_cache(maxsize=1)
def clean_history():
    path=snapshot[0]/"hal_observations.parquet" if snapshot else SOURCE/"clean_hal_daily.parquet"
    columns=["series_id","date","min_price","max_price","mid_price","product_id","product_name","category","unit"]
    if snapshot and snapshot[1].get("has_arrival_metadata"):
        columns.append("available_at")
    f=pd.read_parquet(path,columns=columns)
    return f.set_index("series_id").sort_values("date")


@lru_cache(maxsize=1)
def feature_dtypes():
    path=ROOT/"configs/integration/feature_dtypes.json"
    if not path.exists():
        path=Path(__file__).resolve().parent/"delivery/feature_dtypes.json"
    return read(path)

@lru_cache(maxsize=8192)
def generated_history(series_id, origin, resolution):
    raw=clean_history().loc[[series_id]].reset_index()
    raw=as_of(raw,origin)
    if resolution=="monthly":
        return monthly_inference(raw,origin,ARCHIVE_START)
    block=for_series(raw,origin,1).tail(1)
    history=weekly_history(block,raw,raw.date.min(),origin)[0] if resolution=="weekly" else block.rename(columns={"forecast_origin":"reference_date"})
    return history,pd.DataFrame()


def as_of(rows, origin):
    mask=rows.date.lt(origin)
    if "available_at" in rows:
        mask &= rows.available_at.isna() | rows.available_at.le(origin)
    return rows.loc[mask]


def origin_ceiling(resolution=None):
    if not snapshot:
        return SNAPSHOT+DAY
    cap=snapshot[1].get("origin_ceiling",SNAPSHOT+DAY)
    if resolution=="monthly":
        cap=snapshot[1].get("monthly_origin_ceiling",cap)
    return pd.Timestamp(cap)


def reload_snapshot():
    global snapshot, SNAPSHOT, ARCHIVE_START
    selected.cache_clear()
    candidate=selected(ROOT)
    if candidate is None:
        raise ValueError("Etkin snapshot bulunamadı")
    snapshot=candidate
    SNAPSHOT=pd.Timestamp(snapshot[1]["hal_end"])
    ARCHIVE_START=pd.Timestamp(snapshot[1]["hal_start"])
    catalog.cache_clear()
    clean_history.cache_clear()
    generated_history.cache_clear()


def build_inference_features(series_id,forecast_origin,model_id,*,rebuild=False):
    m=inventory()[model_id]
    schema=m["schema"]
    meta=m["metadata"]
    res=schema["resolution"]
    role=m["kind"]
    core_res="weekly" if model_id=="short_term_direction" else res
    origin=pd.Timestamp(forecast_origin)
    cutoff=pd.Timestamp(meta.get("fit_cutoff",meta.get("training_cutoff")))
    result={"series_id":series_id,"model_id":model_id,"forecast_origin":origin,"data_snapshot_date":SNAPSHOT,
            "model_training_cutoff":cutoff,"retrospective_demo":origin<cutoff,"live":False,
            "snapshot_id":snapshot[1]["snapshot_id"] if snapshot else None,
            "publication_warning":None}
    if res=="monthly" and not pd.isna(origin):
        period=str(origin.to_period("M")-1)
        result["reference_month"]=period
        if snapshot:
            result["publication_warning"]=snapshot[1]["publication_uncertainty"].get(period)
    def fail(code,message):
        return {**result,"status":code,"reason":message,"features":None}
    if origin.tz is not None or pd.isna(origin) or origin!=origin.normalize() or (res=="monthly" and origin.day!=1):
        return fail("INVALID_FORECAST_ORIGIN","İstanbul takvim günü ve aylık görevde ayın ilk günü gerekir.")
    if get_product(series_id) is None:
        return fail("UNKNOWN_SERIES","Ürün serisi kayıtlı değil.")
    if series_id not in supported_series(model_id):
        return fail("UNSUPPORTED_SERIES","Seri kayıtlı modelin destek listesinde bulunmuyor.")
    if origin>origin_ceiling(res):
        if res=="monthly" and (origin-pd.offsets.MonthBegin(1))<=SNAPSHOT<origin-DAY:
            return fail("INVALID_REFERENCE_PERIOD","Önceki takvim ayı veri anlık görüntüsünde tamamlanmamış.")
        return fail("DATA_STALE","Başlangıcın önceki günü anlık görüntünün dışında.")
    recent=clean_history().loc[[series_id]]
    past=as_of(recent,origin)
    ref_start=origin-pd.offsets.MonthBegin(1) if res=="monthly" else origin-7*DAY
    ref=past[past.date.ge(ref_start)]
    if past.empty or (role=="classification" and core_res=="weekly" and len(ref)<4):
        return fail("INSUFFICIENT_HISTORY","Tahmin anında yeterli geçmiş gözlem yok.")
    if res=="monthly" and (ref.empty or ((role=="classification" or model_id=="monthly_max") and (len(ref)<np.ceil(.4*(origin-ref_start).days) or ((ref.date.dt.day-1)//7).nunique()<3))):
        return fail("INVALID_REFERENCE_PERIOD","Tam referans ayında %40 gün ve üç dilim koşulu sağlanmıyor.")
    use_archive=origin<=ARCHIVE_END and not rebuild
    hist=partition(SOURCE/f"common_{core_res}_features.parquet",series_id,origin) if use_archive else pd.DataFrame()
    if hist.empty and (core_res!="monthly" or snapshot):
        hist,seasonal_generated=generated_history(series_id,origin,core_res)
    else:
        seasonal_generated=pd.DataFrame()
    if len(hist)!=1:
        return fail("MISSING_REQUIRED_FEATURE","Bu başlangıç için doğrulanmış as-of geçmiş özellik satırı yok.")
    h=hist.iloc[0].to_dict()
    if pd.notna(h.get("last_price_date")) and pd.Timestamp(h["last_price_date"])>=origin:
        raise ValueError("Gelecek HAL gözlemi")
    size=1 if model_id=="short_term_direction" else {"daily":7,"weekly":4,"monthly":6}[res]
    targets=[]
    for i in range(1,size+1):
        if res=="monthly":
            lo=origin+pd.offsets.MonthBegin(i-1); hi=lo+pd.offsets.MonthEnd()
        else:
            stride=7 if core_res=="weekly" else 1
            lo=origin+((i-1)*stride+1)*DAY; hi=lo+(stride-1)*DAY
        targets.append({"horizon":i,"target_start":lo,"target_end":hi})
    calendar_file={"daily":"daily","weekly":"weekly_4h","monthly":"monthly_6h"}[core_res]
    path=SOURCE/f"{calendar_file}_regression_dataset.parquet"
    fields=pq.ParquetFile(path).schema.names
    safe=[c for c in fields if c=="horizon" or c.startswith(("baseline_seasonal_","seasonal_source_"))
          or "_target_month_" in c]
    archive=(pd.read_parquet(path,columns=safe,filters=[("series_id","=",series_id),("reference_date","=",origin)])
             if use_archive else seasonal_generated if not seasonal_generated.empty else pd.DataFrame(columns=safe))
    if not archive.horizon.is_unique:
        raise ValueError("Yinelenen sezon anahtarı")
    archive=archive.set_index("horizon")
    if role=="regression":
        order=list(schema["runtime_inputs"])
    else:
        order=list(meta["feature_allowlist"])
    fx={}
    if any(c.startswith(("usd_","eur_")) for c in order):
        table=fx_table(res)
        from_archive=origin in table.index and not rebuild
        if from_archive:
            fx=table.loc[origin].to_dict()
        elif snapshot:
            fx=fx_at(origin,res,ROOT)
        elif res=="daily":
            fx=daily_fx(origin,ROOT) or {}
        if fx and fx["fx_available_date"]>origin:
            raise ValueError("Gelecekteki kur erişim tarihi")
        if any(key not in fx or not np.isfinite(fx[key]) for key in order if key.startswith(("usd_","eur_")) and
               (not from_archive or key in ("usd_try","eur_try"))):
            return fail("MISSING_EXTERNAL_DATA","Başlangıç için erişilebilir USD/EUR kaydı yok.")
    records=[]
    for target in targets:
        i=target["horizon"]
        d=target["target_start"]
        row={**h,**fx,"horizon":i,"origin_month":h.get("origin_month",origin.month),
             "origin_day_of_week":origin.dayofweek,"target_month_number":d.month,"target_weekday":d.dayofweek,
             "target_iso_week":d.isocalendar().week,"target_year":d.year,"target_day_of_year":d.dayofyear,
             "target_is_weekend":d.dayofweek>=5}
        if i in archive.index:
            extra=archive.loc[i].to_dict()
            for column,value in extra.items():
                if column.startswith("seasonal_source_") and pd.notna(value) and pd.Timestamp(value)>=origin:
                    raise ValueError("Gelecekteki mevsimsel kaynak")
            row.update(extra)
        if core_res!="monthly":
            source_day=(d-7*DAY) if core_res=="daily" else (target["target_end"]-364*DAY)
            anchor=source_day if core_res=="daily" else source_day-6*DAY
            seasonal=past[past.date.between(anchor,source_day)]
            for side in ("min","max","mid"):
                row.setdefault(f"baseline_seasonal_{side}",seasonal[f"{side}_price"].mean() if source_day<origin else np.nan)
        for side in ("min","max"):
            row[f"adapter_baseline_recent_{side}"]=(h[f"last_{side}_price"] if res=="daily" else
                  h[f"{side}_rolling_mean_7d"] if res=="weekly" else ref[f"{side}_price"].mean())
            row[f"adapter_baseline_seasonal_{side}"]=row.get(f"baseline_seasonal_{side}",np.nan)
        if model_id=="monthly_max":
            row["_monthly_reference"]=ref.max_price.mean()
        if set(order)-row.keys():
            return fail("MISSING_REQUIRED_FEATURE","Arşivde eksik özellik: "+", ".join(sorted(set(order)-row.keys())))
        records.append({name:row[name] for name in order})
    X=pd.DataFrame(records,columns=order)
    if role=="regression" and meta.get("rule",{}).get("kind")=="model":
        reference=meta["components"][meta["rule"]["label"]]["spec"].get("reference")
        if reference:
            values=X[reference].to_numpy(dtype=float)
            if not (np.isfinite(values)&(values>0)).all():
                return fail("MISSING_REFERENCE_BASELINE","Kayıtlı fiyat dönüşümünün zorunlu geçmiş referans fiyatı yok.")
    cats=set(schema["categorical"])
    for c in order:
        if c not in cats:
            X[c]=pd.to_numeric(X[c])
            if np.isinf(X[c]).any():
                return fail("MISSING_REQUIRED_FEATURE",f"Sonsuz özellik: {c}")
    try:
        X=X.astype(feature_dtypes()[model_id])
        validate_feature_schema(X,model_id)
    except (TypeError,ValueError) as exc:
        return fail("FEATURE_SCHEMA_ERROR",str(exc))
    result.update(status="AVAILABLE",reason=None,features=X,targets=targets,reference_observations=len(ref),
                  reference_mid_price=ref.mid_price.mean(),last_observation_date=past.date.max(),
                  fx_available_date=fx.get("fx_available_date"),fx_observation_date=fx.get("fx_observation_date"))
    if model_id=="short_term_direction":
        result["targets"]=[{"target_start":origin+DAY,"target_end":origin+7*DAY}]
    return result







@lru_cache(maxsize=10)
def supported_series(model_id):
    item=inventory()[model_id]
    if item["kind"]=="classification":
        return frozenset(item["metadata"]["supported_series"])
    return frozenset(load_model(item).supported_series)


def get_forecast_availability(series_id,forecast_origin):
    results={}
    for key in inventory():
        row=build_inference_features(series_id,forecast_origin,key)
        results[key]={k:v for k,v in row.items() if k!="features"}
    results["cluster_lookup"]=get_cluster_metadata(series_id)
    return results


def validate_feature_schema(features, model_id):
    item=inventory()[model_id]
    schema=item["schema"]
    order=item["metadata"]["feature_allowlist"] if item["kind"]=="classification" else schema["runtime_inputs"]
    if list(features)!=list(order):
        raise ValueError("Özellik sırası veya sütunlar model şemasıyla uyuşmuyor.")
    if any(str(features[c].dtype)!=feature_dtypes()[model_id][c] for c in order):
        raise ValueError("Özellik veri tipleri model sözleşmesiyle uyuşmuyor.")
    for key in order:
        if key not in schema["categorical"]:
            if not pd.api.types.is_numeric_dtype(features[key]) or np.isinf(features[key]).any():
                raise ValueError(f"Geçersiz sayısal özellik: {key}")
    return True






