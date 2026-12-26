"""Schema, input loading and explicit model feature selection."""
from dataclasses import dataclass, field
from pathlib import Path
import csv
import re

import numpy as np
import pandas as pd

from common.data.eligibility import effective_observations,observation_roles


@dataclass(frozen=True)
class DatasetSchema:
    resolution: str
    task: str
    target: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    series: str = "series_id"
    origin: str = "forecast_origin"
    horizon: str | None = "horizon"
    start: str = "target_start"
    end: str = "target_end"
    available: str = "target_available_at"
    category: str | None = "category"
    keys: tuple[str, ...] = ()
    metadata: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    external: dict[str, str] = field(default_factory=dict)
    calendar: dict[str, str] = field(default_factory=dict)
    observation_columns: dict[str, str] = field(default_factory=dict)
    membership_columns: dict[str, str] = field(default_factory=dict)
    monthly_origin_policy: str = "next_month"
    feature_order: tuple[str, ...] = ()

    @property
    def features(self):
        return tuple(self.feature_order) if self.feature_order else (*self.numeric, *self.categorical)

    @property
    def uses_horizon(self):
        return not (self.resolution == "daily" and self.task == "classification")

    @property
    def primary_key(self):
        return self.keys or (self.series, self.origin, *((self.horizon,) if self.uses_horizon else ()))

    @property
    def required(self):
        return tuple(dict.fromkeys((self.series, self.origin, self.start, self.end, self.available,
                                    self.target, *self.primary_key, *self.features,
                                    *((self.horizon,) if self.uses_horizon else ()),
                                    *((self.category,) if self.category else ()),
                                    *self.metadata, *self.external.values(), *self.observation_columns.values(),
                                    *self.membership_columns.values())))

    def check(self):
        if self.task not in {"regression", "classification"} or self.resolution not in {"daily", "weekly", "monthly"}:
            raise ValueError("Geçersiz görev veya çözünürlük")
        if self.monthly_origin_policy not in {"next_month","include_origin_month_on_first_day"}:
            raise ValueError("Aylık başlangıç sözleşmesi geçersiz")
        reserved = (self.series, self.origin, self.start, self.end, self.available, self.target)
        if len(set(reserved)) != len(reserved) or (self.uses_horizon and self.horizon in (*reserved, None)):
            raise ValueError("Şema rolleri farklı sütunlar olmalı")
        if len(set((*self.numeric,*self.categorical)))!=len(self.numeric)+len(self.categorical) or set(self.features)!=set((*self.numeric,*self.categorical)):
            raise ValueError("Özellik sırası izin listesiyle uyuşmuyor")
        if (not self.features or len(set(self.features)) != len(self.features)
                or not all(isinstance(name,str) and name.strip() for name in self.required)):
            raise ValueError("Geçerli ve tekil özellik izin listesi gerekli")
        if self.series in self.numeric or self.category in self.numeric:
            raise ValueError("Kimlik ve kategori sayısal özellik olamaz")
        expected_key = {self.series, self.origin} | ({self.horizon} if self.uses_horizon else set())
        if len(set(self.primary_key)) != len(self.primary_key) or not expected_key.issubset(self.primary_key):
            raise ValueError("Şema anahtarı seri, başlangıç ve gereken horizon alanını içermeli")
        if self.uses_horizon and self.horizon not in self.numeric:
            raise ValueError("Horizon izin listesinde sayısal olmalı")
        if not self.uses_horizon and self.horizon in self.features:
            raise ValueError("Yedi günlük sınıflandırma horizon kullanmaz")
        reserved = {self.target, self.start, self.end, self.available, self.origin,
                    *self.metadata, *self.forbidden, *self.external.values(), *self.observation_columns.values(),
                    *self.membership_columns.values()}
        if self.observation_columns and set(self.observation_columns)!=observation_roles(self.resolution,self.task):
            raise ValueError('Gözlem sözleşmesi eksik veya geçersiz')
        leakage = re.compile(r"(?i)(^target_|^future_|^actual_|^observed_|^realized_|^label($|_)|^y_true$|^split($|_)|^fold($|_)|^partition($|_)|^product_name$)")
        if any(name in reserved or (leakage.search(name) and name not in self.calendar and name != self.horizon) for name in self.features):
            raise ValueError("İzin listesinde hedef veya değerlendirme alanı var")
        if not self.calendar.keys() <= set(self.numeric) or not set(self.calendar.values()) <= {"month","weekday","day","day_of_year","year","iso_week","is_weekend"} or self.horizon in self.calendar:
            raise ValueError("Hedef takvim özellikleri açık ve sayısal tanımlanmalı")
        if not self.external.keys() <= set(self.features):
            raise ValueError("Dış etken yalnızca açık izin listesinde tanımlanabilir")


def parse_days(values, name):
    dates = pd.to_datetime(values, format="ISO8601", errors="raise")
    if (isinstance(dates.dtype, pd.DatetimeTZDtype) or not pd.api.types.is_datetime64_any_dtype(dates)
            or dates.isna().any() or dates.ne(dates.dt.normalize()).any()):
        raise ValueError(f"{name} İstanbul takvim günü olmalı")
    return dates


def validate(frame, schema):
    schema.check()
    missing = set(schema.required) - set(frame.columns)
    if missing or frame.columns.has_duplicates or frame.empty:
        raise ValueError(f"Boş veri, yinelenen sütun veya eksik sütunlar: {sorted(missing)}")
    frame = frame.loc[:, list(schema.required)].copy()
    for name in dict.fromkeys((schema.series, *schema.categorical, *((schema.category,) if schema.category else ()))):
        values = frame[name].dropna()
        if not all(isinstance(value,str) for value in values):
            raise ValueError(f"{name} metin olmalı")
        frame[name] = frame[name].astype("string")
    for name in dict.fromkeys((schema.origin,schema.start,schema.end,schema.available,*schema.external.values())):
        # Missing provenance is allowed only where that feature itself is missing.
        if name in schema.external.values() and frame[name].isna().any():
            present = frame[name].notna()
            frame[name] = parse_days(frame.loc[present,name],name).reindex(frame.index)
        else:
            frame[name] = parse_days(frame[name],name)
    for name in (*schema.numeric, schema.target):
        if not pd.api.types.is_numeric_dtype(frame[name]) or pd.api.types.is_bool_dtype(frame[name]):
            raise ValueError(f"{name} sayısal olmalı")
        if np.isinf(frame[name].to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"{name} sonsuz değer içeriyor")
    if (frame[list(schema.primary_key)].isna().any().any() or frame.duplicated(list(schema.primary_key)).any()
            or frame[schema.series].str.strip().eq("").any()):
        raise ValueError("Boş veya yinelenen kayıt anahtarı")
    if schema.uses_horizon:
        limit = {"daily":7, "weekly":4, "monthly":6}[schema.resolution]
        h = frame[schema.horizon]
        if h.isna().any() or not h.isin(range(1,limit+1)).all():
            raise ValueError("Horizon aralık dışında veya tamsayı değil")
    if schema.task == "classification" and not frame[schema.target].dropna().isin([0,1,2]).all():
        raise ValueError("Sınıf etiketleri 0, 1 ve 2 olmalı")
    calendar = frame[schema.start].dt
    for feature, unit in schema.calendar.items():
        if unit=="iso_week":
            expected=calendar.isocalendar().week
        elif unit=="is_weekend":
            expected=calendar.weekday.ge(5).astype(int)
        else:
            expected=getattr(calendar,unit)
        if not frame[feature].eq(expected).fillna(False).all():
            raise ValueError(f"Hedef takvim alanı hesaplanan günle uyuşmuyor: {feature}")
    for feature, release in schema.external.items():
        invalid = frame[feature].notna() & (frame[release].isna() | frame[release].gt(frame[schema.origin]))
        if invalid.any():
            raise ValueError(f"Tahmin anında erişilemeyen dış değişken: {feature}")
    eligible = effective_observations(frame,schema)
    if schema.task=='classification' and (frame[schema.target].notna() & ~eligible).any():
        raise ValueError('Yetersiz gözlemli etkin sınıflandırma etiketi')
    return frame


def load_dataset(path, schema):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig",newline="") as stream:
            header = next(csv.reader(stream),[])
        if len(header) != len(set(header)):
            raise ValueError("CSV yinelenen sütun adı içeriyor")
        strings = {name:"string" for name in (schema.series,*schema.categorical,
                                               *((schema.category,) if schema.category else ()))}
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=strings,
                            keep_default_na=False, na_values=["", "NaN", "nan", "NULL"],
                            usecols=lambda name: name in schema.required)
    elif path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        available = set(pq.ParquetFile(path).schema_arrow.names)
        frame = pd.read_parquet(path, columns=[name for name in schema.required if name in available])
    else:
        raise ValueError("Yalnızca CSV ve Parquet desteklenir")
    return validate(frame, schema)


def select_features(frame, schema):
    schema.check()
    return frame.loc[:, list(schema.features)]
