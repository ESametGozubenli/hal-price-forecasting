"""Predict from a verified final package and previously validated HAL feature rows."""
import hashlib
import json
from pathlib import Path
import sys

# Direct script execution puts classification/scripts on sys.path. Persisted
# preprocessors reference common.* by module name under the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(directory):
    directory=Path(directory)
    for line in (directory/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        sha,name=line.split("  ",1)
        if digest(directory/name)!=sha:
            raise ValueError(f"Model dosyası SHA-256 uyuşmazlığı: {name}")
    meta=json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
    pkg=joblib.load(directory/"pipeline.joblib")
    prep=pkg["preprocessing"]
    expected=meta["feature_schema"]
    actual=list(prep.feature_names_in_) if hasattr(prep,"feature_names_in_") else [*prep.numeric,*prep.categorical]
    order=meta["feature_allowlist"] if hasattr(prep,"feature_names_in_") else [*expected["numeric"],*expected["categorical"]]
    if list(pkg["model"].classes_)!=meta["class_order"] or actual!=order:
        raise ValueError("Model şeması veya sınıf sırası")
    return pkg,meta


def infer(directory, rows, *, observed_through, history_verified):
    """Return prediction records for eligible prepared rows, with raw probabilities."""
    return infer_loaded(*load(directory), rows, observed_through=observed_through,
                        history_verified=history_verified)


def infer_loaded(pkg, m, rows, *, observed_through, history_verified):
    """Apply the frozen classification contract to an already loaded package."""
    schema=m["feature_schema"]
    order=m["feature_allowlist"]
    ident=[*schema["keys"]] if schema["keys"] else ["series_id","reference_date"]+(
        ["horizon"] if m["resolution"]!="daily" else [])
    needed={*ident,"target_start_date","target_end_date",*order}
    if not needed<=set(rows):
        raise ValueError("Beklenen tahmin ve özellik sütunları eksik")
    if rows.duplicated(ident).any():
        raise ValueError("Tekrarlı tahmin anahtarı")
    f=rows.copy()
    for c in ("reference_date","target_start_date","target_end_date"):
        f[c]=pd.to_datetime(f[c],format="ISO8601")
        if f[c].isna().any() or not f[c].eq(f[c].dt.normalize()).all() or f[c].dt.tz is not None:
            raise ValueError("Tarih alanları İstanbul takvim günü olmalı")
    origin=f.reference_date
    if m["resolution"]=="monthly":
        h=pd.to_numeric(f.horizon)
        if not (h.isin(range(1,7)) & origin.dt.is_month_start).all():
            raise ValueError("Aylık başlangıç veya horizon")
        first=(origin.dt.to_period("M")+(h.astype(int)-1).to_numpy()).dt.to_timestamp()
        last=first+pd.offsets.MonthEnd()
    elif m["resolution"]=="weekly":
        h=pd.to_numeric(f.horizon)
        if not h.isin(range(1,5)).all():
            raise ValueError("Haftalık horizon")
        first=origin+pd.to_timedelta(h*7-6,unit="D")
        last=origin+pd.to_timedelta(h*7,unit="D")
    else:
        if "horizon" in f:
            raise ValueError("Kısa vadeli çıktıda horizon alanı yoktur")
        first,last=origin+pd.Timedelta(days=1),origin+pd.Timedelta(days=7)
    if not first.eq(f.target_start_date).all() or not last.eq(f.target_end_date).all():
        raise ValueError("Hedef takvimi uyuşmuyor")
    seen=pd.Timestamp(observed_through)
    if pd.isna(seen) or seen.tz is not None or seen!=seen.normalize():
        raise ValueError("Girdi veri tarihi geçerli bir yerel takvim günü olmalı")
    verified=np.asarray(history_verified,dtype=bool)
    if verified.ndim!=1 or len(verified)!=len(f):
        raise ValueError("Satır başına ayrı geçmiş ve erişilebilirlik doğrulaması gerekli")
    num=list(schema["numeric"])
    finite=np.isfinite(f[num].to_numpy(dtype=float)) | f[num].isna().to_numpy()
    usable=(verified & f.series_id.isin(m["supported_series"]).to_numpy() &
            f.category.isin(m["supported_categories"]).to_numpy() & finite.all(1) &
            f[num].notna().any(axis=1).to_numpy() & ((origin-pd.Timedelta(days=1))<=seen).to_numpy())
    out=f[ident+["target_start_date","target_end_date"]].copy()
    if m["resolution"]!="daily":
        out["horizon"]=out.horizon.astype("int8")
    if m["resolution"]=="monthly":
        out["target_month"]=f.target_start_date.dt.strftime("%Y-%m")
    out["prediction"]=pd.Series(pd.NA,index=out.index,dtype="Int8")
    out[["prob_0","prob_1","prob_2"]]=np.nan
    out["model_version"]=m["artifact_version"]
    out["data_observed_through"]=seen
    out["validity"]=np.where(usable,"valid","invalid_or_insufficient")
    if usable.any():
        x=pkg["preprocessing"].transform(f.loc[usable,order])
        p=np.asarray(pkg["model"].predict_proba(x),dtype=float)
        if p.shape!=(usable.sum(),3) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-6,rtol=0):
            raise ValueError("Model geçersiz sınıf olasılıkları üretti")
        out.loc[usable,["prob_0","prob_1","prob_2"]]=p
        out.loc[usable,"prediction"]=(p*np.asarray(m["weights"])).argmax(1).astype("int8")
    return out


def verify(directory):
    directory=Path(directory)
    sample=pd.read_parquet(directory/"sample_inputs.parquet")
    raw=pd.read_parquet(directory/"sample_output.parquet")
    meta=json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
    actual=infer(directory,sample,observed_through=meta["data_snapshot"],history_verified=np.ones(len(sample),dtype=bool))
    keys=["series_id","reference_date","target_start_date","target_end_date","prediction","validity","model_version","data_observed_through"]
    if "horizon" in raw:
        keys.append("horizon")
    if "target_month" in raw:
        keys.append("target_month")
    pd.testing.assert_frame_equal(actual[keys].reset_index(drop=True),raw[keys].reset_index(drop=True),check_dtype=False)
    np.testing.assert_allclose(actual[["prob_0","prob_1","prob_2"]],raw[["prob_0","prob_1","prob_2"]],atol=1e-6,rtol=1e-5)
    print(f"{len(actual)} örnek doğrulandı.")


if __name__=="__main__":
    verify(sys.argv[1])


