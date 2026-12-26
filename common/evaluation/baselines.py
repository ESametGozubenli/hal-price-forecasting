"""Availability-aware baseline references from verified price histories."""
from collections.abc import Callable
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from common.splitting.temporal import DAY,day


def fit_majority(train_labels):
    y = pd.Series(train_labels).dropna()
    if y.empty or not y.isin([0,1,2]).all():
        raise ValueError("Çoğunluk baseline için geçerli eğitim etiketleri gerekli")
    return DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y),1)),y)


def regression_reference(history,origin,method,*,target_start=None,target_end=None,
                         min_observations=None,seasonal_week_mapper:Callable|None=None):
    """Price history for one series with date, available_at and price fields."""
    origin = day(origin)
    required = {"date","available_at","price"}
    if not required <= set(history.columns):
        raise ValueError("Baseline için fiyat ve erişim tarihleri gerekli")
    history = history.copy()
    history["date"] = pd.to_datetime(history.date)
    history["available_at"] = pd.to_datetime(history.available_at)
    if history.date.isna().any() or history.date.duplicated().any():
        raise ValueError("Baseline tarihleri tekil olmalı")
    if (history.available_at.notna() & history.available_at.lt(history.date+DAY)).any():
        raise ValueError("Geçersiz fiyat erişim tarihi")
    known = history.loc[history.date.lt(origin) & history.available_at.le(origin) &
                        np.isfinite(history.price)].sort_values("date")
    if method=="last_known":
        return float(known.price.iloc[-1]) if len(known) else np.nan
    if method=="last_week_same_day":
        target = day(target_start)-7*DAY
        values = known.loc[known.date.eq(target),"price"]
        return float(values.iloc[0]) if len(values) else np.nan
    if type(min_observations) is not int or min_observations<1:
        raise ValueError("Dönem baseline için onaylı gözlem eşiği gerekli")
    if method=="last_7_mean":
        first,last = origin-7*DAY,origin-DAY
    elif method=="seasonal_week":
        first,last = day(target_start),day(target_end)
        if (last-first).days != 6:
            raise ValueError('Haftalık baseline yedi günlük hedef ister')
        if seasonal_week_mapper is None:
            first,last = first-364*DAY,last-364*DAY
        else:
            first,last = map(day,seasonal_week_mapper(first,last))
    elif method in {"last_complete_month","seasonal_month"}:
        month = (origin.to_period("M")-1 if method=="last_complete_month"
                 else day(target_start).to_period("M")-12)
        first,last = month.start_time,month.end_time.normalize()
    else:
        raise ValueError("Bilinmeyen referans yöntemi")
    if first>last or last+DAY>origin:
        return np.nan
    block = history.loc[history.date.between(first,last) & np.isfinite(history.price)]
    # A period average cannot include values released after the origin or silently
    # drop such values from an otherwise defined historical period.
    if len(block)<min_observations or not block.available_at.le(origin).all():
        return np.nan
    return float(block.price.mean())
