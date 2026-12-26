"""Metrics and prediction checks for regression and direction classification."""
from decimal import Decimal,InvalidOperation
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support,r2_score

CLASSES = (0,1,2)
CLASS_NAMES = {0:"Düşüş",1:"Yatay",2:"Artış"}


def _array(values):
    return (values.to_numpy(dtype=float,na_value=np.nan) if isinstance(values,pd.Series)
            else np.asarray(values,dtype=float))


def _paired(actual,prediction,mask=None):
    y,p = _array(actual),_array(prediction)
    if y.ndim!=1 or y.shape!=p.shape:
        raise ValueError("Hedef ve tahmin boyutları eşleşmeli")
    valid = np.isfinite(y)&np.isfinite(p)
    if mask is not None:
        m = pd.Series(mask,dtype="boolean").fillna(False).to_numpy(dtype=bool)
        if m.shape!=y.shape:
            raise ValueError("Gözlem maskesi boyutu uyuşmuyor")
        valid &= m
    return y,p,valid


def regression_metrics(actual,prediction,series=None,mask=None):
    y,p,valid = _paired(actual,prediction,mask)
    n = int(valid.sum())
    errors = np.abs(y[valid]-p[valid])
    mae = float(errors.mean()) if n else np.nan
    if series is None:
        macro = np.nan
    else:
        groups = np.asarray(series)
        if groups.shape != y.shape:
            raise ValueError("Seri kimliği boyutu uyuşmuyor")
        macro = pd.Series(errors).groupby(groups[valid],dropna=False).mean().mean()
    r2_ok = n>=2 and np.ptp(y[valid])>0
    return dict(n=n,mae=mae,micro_mae=mae,macro_mae=float(macro),
                rmse=float(np.sqrt(np.mean(errors**2))) if n else np.nan,
                r2=float(r2_score(y[valid],p[valid])) if r2_ok else np.nan,
                r2_status="ok" if r2_ok else ("insufficient" if n<2 else "constant_target"))


def classification_metrics(actual,prediction,mask=None):
    y,p,valid = _paired(actual,prediction,mask)
    y,p = y[valid],p[valid]
    if not np.isin(y,CLASSES).all() or not np.isin(p,CLASSES).all():
        raise ValueError("Bilinmeyen sınıf etiketi")
    precision,recall,f1,support = (precision_recall_fscore_support(y.astype(int),p.astype(int),labels=CLASSES,zero_division=0) if len(y) else (np.zeros(3),np.zeros(3),np.zeros(3),np.zeros(3,dtype=int)))
    n = len(y)
    return dict(n=n,accuracy=float(accuracy_score(y,p)) if n else np.nan,
                macro_precision=float(precision.mean()) if n else np.nan,
                macro_recall=float(recall.mean()) if n else np.nan,
                macro_f1=float(f1.mean()) if n else np.nan,
                weighted_f1=float(np.average(f1,weights=support)) if n else np.nan,
                labels=list(CLASSES),absent_classes=[k for k,s in zip(CLASSES,support) if s==0],
                class_metrics={k:dict(precision=float(a),recall=float(b),f1=float(c),support=int(d))
                               for k,a,b,c,d in zip(CLASSES,precision,recall,f1,support)},
                confusion_matrix=(confusion_matrix(y.astype(int),p.astype(int),labels=CLASSES).tolist() if n else [[0]*3 for _ in CLASSES]))


def grouped_metrics(frame,columns,task,series="series_id",actual="actual",prediction="prediction"):
    rows = []
    for column in columns:
        for value,group in frame.groupby(column,dropna=False,observed=True):
            result = (regression_metrics(group[actual],group[prediction],group[series])
                      if task=="regression" else classification_metrics(group[actual],group[prediction]))
            rows.append(dict(group=column,value=value,**result))
    return rows


def fold_summary(results,fields):
    frame = pd.DataFrame(results)
    return {name:dict(mean=frame[name].mean(),std=frame[name].std(ddof=0),n=int(frame[name].count()))
            for name in fields}


def matched_weekly(frame, series="series_id",origin="forecast_origin",horizon="horizon",
                   observed="observed_horizon_mask"):
    keys = [series,origin]
    if frame.duplicated([*keys,horizon]).any() or not frame[horizon].isin(range(1,8)).all():
        raise ValueError("Günlük haftalık gruplamada horizon tekil ve 1–7 olmalı")
    mask = frame[observed].astype("boolean").fillna(False)
    values = frame[["actual","prediction"]].to_numpy(dtype=float,na_value=np.nan)
    mask &= np.isfinite(values).all(axis=1)
    return frame.loc[mask].groupby(keys,as_index=False).agg(
        actual=("actual","mean"),prediction=("prediction","mean"),observed_days=(horizon,"size"))


def shared_comparison(frame,baseline,*,classification=False,series="series_id"):
    shared = np.isfinite(frame[["actual","prediction",baseline]].to_numpy(dtype=float,na_value=np.nan)).all(axis=1)
    f = frame.loc[shared]
    def score(pred):
        return (classification_metrics(f.actual,f[pred]) if classification
                else regression_metrics(f.actual,f[pred],f[series]))
    evaluable = np.isfinite(frame[["actual","prediction"]].to_numpy(dtype=float,na_value=np.nan)).all(axis=1)
    return {"model":score("prediction"),"baseline":score(baseline),"baseline_covered":int(shared.sum()),
            "baseline_denominator":int(evaluable.sum()),
            "baseline_coverage":float(shared.sum()/evaluable.sum()) if evaluable.any() else np.nan,
            "excluded":int((~shared).sum()),"missing_baseline":int(frame[baseline].isna().sum())}


def direction(reference,future,threshold):
    try:
        ref,price,limit = (Decimal(str(v)) for v in (reference,future,threshold))
    except InvalidOperation as exc:
        raise ValueError("Geçersiz fiyat veya eşik") from exc
    if not all(value.is_finite() for value in (ref,price,limit)) or ref<=0 or price<0 or limit<0:
        raise ValueError("Geçersiz fiyat veya eşik")
    # Compare absolute differences with an exact scaled threshold before division.
    delta,bound = price-ref,ref*limit
    return 2 if delta>bound else (0 if delta< -bound else 1)


def direction_agreement(regression_direction,classified):
    y,p,valid = _paired(regression_direction,classified)
    if not np.isin(y[valid],CLASSES).all() or not np.isin(p[valid],CLASSES).all():
        raise ValueError("Bilinmeyen sınıf etiketi")
    return {"n":int(valid.sum()),"agreement":float((y[valid]==p[valid]).mean()) if valid.any() else np.nan,
            "cross_tab":(confusion_matrix(y[valid].astype(int),p[valid].astype(int),labels=CLASSES).tolist() if valid.any() else [[0]*3 for _ in CLASSES]),"labels":list(CLASSES)}


def price_outputs(minimum,maximum):
    low,high = np.asarray(minimum,dtype=float),np.asarray(maximum,dtype=float)
    if low.ndim!=1 or low.shape!=high.shape:
        raise ValueError("Min/maks tahminleri eş boyutlu olmalı")
    return pd.DataFrame(dict(predicted_min=low,predicted_max=high,predicted_midpoint=(low+high)/2,
                             negative=(low<0)|(high<0),inverted=low>high,nonfinite=~(np.isfinite(low)&np.isfinite(high))))


def resolution_difference(daily_aggregated,weekly,keys,*,daily_value="prediction",weekly_value="prediction"):
    compared = daily_aggregated[[*keys,daily_value]].rename(columns={daily_value:"daily_week_mean"}).merge(
        weekly[[*keys,weekly_value]].rename(columns={weekly_value:"direct_week_mean"}),on=keys,validate="one_to_one")
    return compared.assign(difference=compared.daily_week_mean-compared.direct_week_mean)


def daily_weekly_h1_difference(daily,weekly,series="series_id",origin="forecast_origin",
                               horizon="horizon",observed=None):
    """Measure differences without changing predictions; observed is evaluation-only."""
    keys=[series,origin]
    if daily.duplicated([*keys,horizon]).any() or not daily[horizon].isin(range(1,8)).all():
        raise ValueError("Günlük tahminde seri–başlangıç–horizon tekil ve 1–7 olmalı")
    if observed is not None:
        aggregate=matched_weekly(daily,series,origin,horizon,observed)
    else:
        finite=daily.loc[np.isfinite(_array(daily.prediction))]
        aggregate=finite.groupby(keys,as_index=False).agg(prediction=("prediction","mean"),days=(horizon,"size"))
        aggregate=aggregate.loc[aggregate.days.eq(7)]
    first=weekly.loc[weekly[horizon].eq(1)]
    return resolution_difference(aggregate,first,keys)
