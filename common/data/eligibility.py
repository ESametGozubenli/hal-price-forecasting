"""Observation eligibility rules for already prepared, audited deliveries."""
import numpy as np
import pandas as pd


def _counts(frame,column,limit):
    value = frame[column]
    if (not pd.api.types.is_numeric_dtype(value) or pd.api.types.is_bool_dtype(value)
            or value.isna().any() or not value.mod(1).eq(0).all()
            or not (value.ge(0) & value.le(limit)).all()):
        raise ValueError(f"Geçersiz gözlem sayısı: {column}")
    return value


def _boolean(frame,column):
    values = frame[column]
    if values.isna().any() or not values.isin([True,False]).all():
        raise ValueError(f"Geçersiz uygunluk maskesi: {column}")
    return values.astype(bool)


def observation_roles(resolution,task):
    if resolution=="daily" and task=="regression":
        return {"observed"}
    roles = {"target_days"}
    if resolution=="monthly":
        roles.add("target_sections")
        if task=="classification":
            roles.update({"reference_days","reference_sections","reference_month"})
    elif task=="classification":
        roles.add("reference_days")
        if resolution=="weekly":
            roles.add("full_group")
    return roles


def effective_observations(frame,schema):
    """Return the principal eligibility mask, independent of nominal split."""
    columns = schema.observation_columns
    if not columns:
        return pd.Series(True,index=frame.index)
    if set(columns)!=observation_roles(schema.resolution,schema.task):
        raise ValueError("Gözlem sözleşmesi eksik veya geçersiz")
    if schema.resolution=="daily" and schema.task=="regression":
        return _boolean(frame,columns["observed"])
    if schema.resolution=="monthly":
        month_days = frame[schema.start].dt.days_in_month
        eligible = (_counts(frame,columns["target_days"],month_days).ge(np.ceil(.4*month_days)) &
                    _counts(frame,columns["target_sections"],(month_days+6)//7).ge(3))
        if task_is_classification(schema):
            ref = pd.to_datetime(frame[columns["reference_month"]],format="ISO8601",errors="raise")
            if (ref.isna().any() or not ref.eq(ref.dt.to_period("M").dt.to_timestamp()).all()
                    or not (ref+pd.offsets.MonthEnd(0)<frame[schema.origin]).all()):
                raise ValueError("Aylık referans tamamlanmış erişilebilir ay olmalı")
            days = ref.dt.days_in_month
            eligible &= (_counts(frame,columns["reference_days"],days).ge(np.ceil(.4*days)) &
                         _counts(frame,columns["reference_sections"],(days+6)//7).ge(3))
        return eligible
    eligible = _counts(frame,columns["target_days"],7).ge(4)
    if task_is_classification(schema):
        eligible &= _counts(frame,columns["reference_days"],7).ge(4)
        if schema.resolution=="weekly":
            keys = [frame[schema.series],frame[schema.origin]]
            good = eligible.groupby(keys).transform("sum").eq(4)
            approved = _boolean(frame,columns["full_group"])
            if not approved.eq(good).all():
                raise ValueError("Tam dört haftalık gözlem maskesi horizon kapsamıyla uyuşmuyor")
            eligible &= approved
    return eligible


def task_is_classification(schema):
    return schema.task=="classification"
