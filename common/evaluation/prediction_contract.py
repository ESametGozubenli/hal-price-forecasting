"""Validation of the future application's supervised forecast records."""
import numpy as np
import pandas as pd

from common.evaluation.metrics import CLASS_NAMES,price_outputs
from common.splitting.temporal import target_window


COMMON=["series_id","resolution","forecast_origin","target_start","target_end","horizon","model_version"]
REGRESSION=COMMON+["product_name","category","predicted_min","predicted_max","predicted_midpoint",
                   "prediction_interval_lower","prediction_interval_upper","latest_data_date"]
CLASSIFICATION=COMMON+["predicted_class","predicted_direction","probability_down","probability_flat","probability_up","threshold"]


def validate_predictions(frame,task,*,monthly_origin_policy="next_month"):
    if task not in {"regression","classification"}:
        raise ValueError("Geçersiz tahmin görevi")
    required=REGRESSION if task=="regression" else CLASSIFICATION
    if frame.empty or frame.columns.has_duplicates or not set(required)<=set(frame):
        raise ValueError("Tahmin sözleşmesi eksik")
    data=frame[required].copy()
    for name in ["series_id","model_version"]:
        if not data[name].map(lambda x:isinstance(x,str) and bool(x.strip())).all():
            raise ValueError(f"Geçersiz {name}")
    dates=["forecast_origin","target_start","target_end"]
    if task=="regression":
        dates.append("latest_data_date")
    for name in dates:
        data[name]=pd.to_datetime(data[name],format="ISO8601",errors="raise")
        if data[name].isna().any():
            raise ValueError("Tahmin tarihleri gerekli")
    if data.duplicated(["series_id","resolution","forecast_origin","horizon","model_version"]).any():
        raise ValueError("Yinelenen tahmin anahtarı")
    for row in data.itertuples(index=False):
        h=None if pd.isna(row.horizon) else row.horizon
        if (row.target_start,row.target_end)!=target_window(row.forecast_origin,row.resolution,h,task,
                                                            monthly_origin_policy=monthly_origin_policy):
            raise ValueError("Tahmin hedef takvimi uyuşmuyor")
    if task=="regression":
        raw=price_outputs(data.predicted_min,data.predicted_max)
        if raw.nonfinite.any() or not np.allclose(raw.predicted_midpoint,data.predicted_midpoint):
            raise ValueError("Tahmin orta noktası veya fiyat değeri geçersiz")
        lo,hi=(pd.to_numeric(data[col],errors="raise") for col in ("prediction_interval_lower","prediction_interval_upper"))
        if not lo.isna().eq(hi.isna()).all() or (lo.notna() & (~np.isfinite(lo)|~np.isfinite(hi)|lo.gt(hi))).any():
            raise ValueError("Geçersiz tahmin aralığı")
        if data.latest_data_date.ge(data.forecast_origin).any():
            raise ValueError("Kaynak tarihi tahmin başlangıcından önce olmalı")
        data["negative"],data["inverted"]=raw.negative.to_numpy(),raw.inverted.to_numpy()
    else:
        cols=["probability_down","probability_flat","probability_up"]
        prob=data[cols].to_numpy(dtype=float)
        classes=data.predicted_class
        if (not classes.isin([0,1,2]).all() or not data.predicted_direction.eq(classes.map(CLASS_NAMES)).all()
                or not np.isfinite(prob).all() or (prob<0).any() or (prob>1).any()
                or not np.isclose(prob.sum(axis=1),1).all()):
            raise ValueError("Geçersiz sınıf, yön veya olasılık")
        if not pd.to_numeric(data.threshold,errors="raise").between(0,1,inclusive="neither").all():
            raise ValueError("Geçersiz yön eşiği")
    return data
