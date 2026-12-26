"""Calendar windows, chronological partitioning and label availability."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from common.data.eligibility import effective_observations


DAY = pd.Timedelta(np.timedelta64(1,"D"))


def day(value):
    value = pd.Timestamp(value)
    if pd.isna(value) or value.tz is not None or value != value.normalize():
        raise ValueError("İstanbul takvim günü gerekli")
    return value


def target_window(origin, resolution, horizon=None, task="regression", full=False,
                  monthly_origin_policy="next_month"):
    origin = day(origin)
    if task not in {"regression","classification"}:
        raise ValueError("Geçersiz görev")
    if resolution == "daily" and task == "classification":
        if horizon is not None:
            raise ValueError("Yedi günlük sınıflandırmada horizon yok")
        return origin+DAY, origin+7*DAY
    limits = {"daily":7,"weekly":4,"monthly":6}
    if resolution not in limits or (not full and (isinstance(horizon,bool) or horizon not in range(1,limits[resolution]+1))):
        raise ValueError("Geçersiz çözünürlük veya horizon")
    if resolution == "monthly":
        if monthly_origin_policy not in {"next_month","include_origin_month_on_first_day"}:
            raise ValueError("Aylık başlangıç sözleşmesi geçersiz")
        month = origin.to_period("M")
        if monthly_origin_policy=="include_origin_month_on_first_day" and origin.day==1:
            month-=1
        first, last = (1,6) if full else (int(horizon),int(horizon))
        return (month+first).start_time, (month+last).end_time.normalize()
    if full:
        return origin+DAY, origin+(7 if resolution=="daily" else 28)*DAY
    h = int(horizon)
    return ((origin+h*DAY,origin+h*DAY) if resolution=="daily"
            else (origin+(7*(h-1)+1)*DAY,origin+7*h*DAY))


def expected_windows(frame, schema, full=False):
    origin = frame[schema.origin]
    if not schema.uses_horizon or (full and schema.resolution != "monthly"):
        return origin+DAY, origin + (28 if schema.resolution=="weekly" else 7)*DAY
    if schema.resolution == "monthly":
        # Use vectorized calendar offsets for all rows.
        months = origin.dt.to_period("M")
        if schema.monthly_origin_policy=="include_origin_month_on_first_day":
            months = months.where(origin.dt.day.ne(1),months-1)
        h = pd.Series(6, index=frame.index) if full else frame[schema.horizon].astype(int)
        shifts = {i:(months+i).dt.to_timestamp() for i in range(1,8)}
        start = shifts[1].copy() if full else shifts[1].where(h.eq(1))
        end = shifts[7]-DAY if full else (shifts[2]-DAY).where(h.eq(1))
        if not full:
            for i in range(2,7):
                start = start.mask(h.eq(i),shifts[i])
                end = end.mask(h.eq(i),shifts[i+1]-DAY)
        return start,end
    h = frame[schema.horizon].astype(int)
    return ((origin+h*DAY,origin+h*DAY) if schema.resolution=="daily"
            else (origin+(7*(h-1)+1)*DAY,origin+7*h*DAY))


def validate_windows(frame, schema):
    start,end = expected_windows(frame,schema)
    if not frame[schema.start].eq(start).all() or not frame[schema.end].eq(end).all():
        raise ValueError("Teslim hedef tarihleri horizon takvimine uymuyor")
    if not frame[schema.available].eq(end+DAY).all():
        raise ValueError("Hedef erişimi +1 takvim günü kuralına uymuyor")


@dataclass(frozen=True)
class Fold:
    name: str
    train_start: str
    train_end: str
    eval_start: str
    eval_end: str
    cutoff: str | None = None

    def dates(self):
        a,b,c,d = map(day,(self.train_start,self.train_end,self.eval_start,self.eval_end))
        if not a <= b < c <= d:
            raise ValueError(f"Kronolojik tarih sırası bozuk: {self.name}")
        return a,b,c,d


def expanding_folds(configs):
    folds = [Fold(**config) for config in configs]
    if not folds or len({f.name for f in folds}) != len(folds):
        raise ValueError("Tekil ve mevcut fold tanımı gerekli")
    for fold in folds:
        fold.dates()
    for old,new in zip(folds,folds[1:]):
        a,b,_,d = old.dates()
        e,f,g,_ = new.dates()
        if a != e or f <= b or f < d or g <= d:
            raise ValueError("Fold'lar genişleyen kronolojik pencere oluşturmuyor")
    return folds


def split_fold(frame, schema, fold, policy, *, validated=False):
    if policy not in {"full","horizon"}:
        raise ValueError("Hedef pencere politikası onaylanmalı")
    if not validated:
        validate_windows(frame,schema)
    a,b,c,d = fold.dates()
    if policy=="full":
        start,end = expected_windows(frame,schema,full=True)
    else:
        start,end = frame[schema.start],frame[schema.end]
    candidate = start.ge(a) & end.le(b)
    eval_mask = start.ge(c) & end.le(d)
    membership = schema.membership_columns.get(fold.name)
    if membership:
        nominal = np.select([candidate,eval_mask], ['train','evaluation'], default='excluded')
        if not frame[membership].eq(nominal).fillna(False).all():
            raise ValueError(f'Teslim nominal bölüm üyeliğiyle uyuşmuyor: {fold.name}')
    if not eval_mask.any():
        raise ValueError(f"Değerlendirme örneği yok: {fold.name}")
    # Include all evaluation origins, even when the target is missing.
    earliest = frame.loc[eval_mask,schema.origin].min()
    cutoff = earliest if fold.cutoff is None else day(fold.cutoff)
    if cutoff > earliest:
        raise ValueError("Fit kesimi ilk değerlendirme başlangıcından ileri")
    late = frame[schema.available].gt(cutoff)
    observed = effective_observations(frame,schema)
    present = frame[schema.target].notna() & observed
    train_mask = candidate & ~late & present
    if not train_mask.any() or not (eval_mask & present).any():
        raise ValueError(f"Geçerli eğitim veya değerlendirme hedefi yok: {fold.name}")
    return frame.loc[train_mask],frame.loc[eval_mask & observed],{
        "fit_cutoff":cutoff.date().isoformat(), "first_evaluation_origin":earliest.date().isoformat(), "late_targets_filtered":int((candidate & late).sum()),
        "missing_train_targets":int((candidate & ~late & ~present).sum()),
        "missing_evaluation_targets":int((eval_mask & ~present).sum()),
        "ineligible_evaluation_rows":int((eval_mask & ~observed).sum()),
    }
