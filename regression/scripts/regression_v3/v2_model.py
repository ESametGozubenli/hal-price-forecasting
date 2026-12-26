"""Reversible monthly price prediction from a fitted preprocessing pipeline."""
import numpy as np
import pandas as pd


def reference_table(monthly, clean_dates):
    """Index completed Burak-style monthly price observations by their availability."""
    raw=monthly.copy()
    raw["forecast_origin"]=pd.PeriodIndex(raw.reference_month,freq="M").to_timestamp()+pd.offsets.MonthBegin()
    raw["label_available_at"]=pd.to_datetime(raw.label_available_at)
    dates=clean_dates[["series_id","date"]].copy()
    dates["date"]=pd.to_datetime(dates.date)
    dates["reference_month"]=dates.date.dt.to_period("M").astype(str)
    dates["section"]=(dates.date.dt.day-1)//7
    sections=dates.groupby(["series_id","reference_month"]).section.nunique()
    raw=raw.join(sections.rename("sections"),on=["series_id","reference_month"],validate="one_to_one")
    if not raw.label_available_at.eq(raw.forecast_origin).all():
        raise ValueError("Aylık referans erişim tarihi sözleşmeye uymuyor")
    raw["qualified"]=(raw.complete_archive_month & raw.observation_count.ge(np.ceil(.4*raw.calendar_days))
                     & raw.sections.ge(3))
    return raw.set_index(["series_id","forecast_origin"])


def reference_values(rows, table, target, method, *, origin_column="reference_date", target_column="target_start_date"):
    """Build the known reference column required by a transformed V2 model."""
    value={"minimum":"min_mean","maximum":"max_mean"}[target]
    origin=pd.to_datetime(rows[origin_column])
    date=origin
    if method.startswith("adapter_baseline_seasonal_"):
        date=pd.to_datetime(rows[target_column])-pd.DateOffset(years=1)+pd.offsets.MonthBegin()
    elif not (method=="_monthly_reference" or method.startswith("adapter_baseline_recent_")):
        raise ValueError("Tanınmayan aylık referans yöntemi")
    if not date.le(origin).all():
        raise ValueError("Gelecekteki referans fiyatı kullanılamaz")
    eligible=table.qualified if method=="_monthly_reference" else table.complete_archive_month
    key=pd.MultiIndex.from_arrays([rows.series_id,date])
    return table[value].where(eligible).reindex(key).to_numpy()


class MonthlyPriceModel:
    def __init__(self, pipeline, representation, feature_order, reference_column):
        self.pipeline = pipeline
        self.representation = representation
        self.feature_order = tuple(feature_order)
        self.reference_column = reference_column

    def predict(self, features):
        """Return TL/kg, with NaN where an eligible reference is unavailable."""
        keep = np.ones(len(features), dtype=bool)
        if self.reference_column:
            ref = features[self.reference_column].to_numpy(dtype=float)
            keep = np.isfinite(ref) & (ref > 0)
        result = np.full(len(features), np.nan)
        if keep.any():
            raw = self.pipeline.predict(features.loc[keep, list(self.feature_order)])
            if self.representation == "log":
                with np.errstate(over="raise", invalid="raise"):
                    raw = ref[keep] * np.exp(raw)
            elif self.representation == "residual":
                raw = ref[keep] + raw
            if not np.isfinite(raw).all():
                raise ArithmeticError("TL/kg tahminde sonlu olmayan değer")
            result[keep] = raw
        return result
