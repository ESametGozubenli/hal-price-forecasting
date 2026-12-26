"""Monthly horizon-wise empirical prediction intervals from held-out residuals."""
import numpy as np
import pandas as pd


def calibrate_monthly(frame, *, min_samples, cutoff=None):
    required={"horizon","actual","prediction","partition","out_of_sample"}
    if not required <= set(frame):
        raise ValueError("Kalibrasyon gözlemi, horizon ve tahmin kökeni gerekli")
    if type(min_samples) is not int or min_samples<1:
        raise ValueError("Asgari kalibrasyon örneği onayı gerekli")
    if not frame.partition.isin(["validation","out_of_fold"]).all() or not frame.out_of_sample.eq(True).fillna(False).all():
        raise ValueError("Kalibrasyon doğrulama veya eğitim dışında bırakılmış OOF örnekleri gerektirir")
    if not frame.horizon.isin(range(1,7)).all():
        raise ValueError("Aylık horizon 1–6 olmalı")
    if cutoff is not None:
        from common.splitting.temporal import day
        if not {"target_available_at","series_id","forecast_origin"} <= set(frame):
            raise ValueError("Kalibrasyon erişim tarihi, seri ve başlangıç gerekli")
        available=pd.to_datetime(frame.target_available_at,format="ISO8601",errors="raise")
        if available.isna().any():
            raise ValueError("Kalibrasyon etiketi erişim tarihi eksik")
        frame=frame.loc[available.le(day(cutoff))]
        if frame.duplicated(["series_id","forecast_origin","horizon"]).any():
            raise ValueError("Kalibrasyon örnek anahtarı yineleniyor")
    values = frame[["actual","prediction"]].to_numpy(dtype=float,na_value=np.nan)
    valid=frame.loc[np.isfinite(values).all(axis=1)]
    residual=valid.actual-valid.prediction
    rows=[]
    for horizon in range(1,7):
        errors=residual.loc[valid.horizon.eq(horizon)]
        low,high=errors.quantile([.05,.95]) if len(errors)>=min_samples else (np.nan,np.nan)
        compatible=valid.loc[valid.horizon.eq(horizon)]
        rows.append(dict(horizon=horizon,n=len(errors),
                         unique_series=compatible.series_id.nunique() if "series_id" in compatible else None,
                         unique_origins=compatible.forecast_origin.nunique() if "forecast_origin" in compatible else None,
                         residual_low=low,residual_high=high,
                         status="calibrated" if len(errors)>=min_samples else "insufficient_samples"))
    return pd.DataFrame(rows)


def apply_monthly_intervals(predictions,calibration):
    result=predictions.merge(calibration,on="horizon",how="left",validate="many_to_one")
    return result.assign(lower=result.prediction+result.residual_low,
                         upper=result.prediction+result.residual_high)


def interval_metrics(actual,lower,upper):
    y,lo,hi=map(lambda x:np.asarray(x,dtype=float),(actual,lower,upper))
    if y.ndim!=1 or y.shape!=lo.shape or lo.shape!=hi.shape:
        raise ValueError("Aralık boyutları eşleşmeli")
    keep=np.isfinite(y)&np.isfinite(lo)&np.isfinite(hi)
    if (lo[keep]>hi[keep]).any():
        raise ValueError("Aralık alt sınırı üst sınırı aşıyor")
    return dict(n=int(keep.sum()),coverage=float(((y[keep]>=lo[keep])&(y[keep]<=hi[keep])).mean()) if keep.any() else np.nan,
                mean_width=float((hi[keep]-lo[keep]).mean()) if keep.any() else np.nan)
