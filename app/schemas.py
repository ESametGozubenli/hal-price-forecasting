"""HTTP response schemas for the existing HAL forecast contract."""
from datetime import date, datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, FiniteFloat

Resolution = Literal["daily", "weekly", "monthly"]
Label = Literal["DOWN", "FLAT", "UP"]
Number = FiniteFloat


class Contract(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)


class ErrorDetail(Contract):
    code: str
    message: str
    details: list[dict] | None = None


class ErrorResponse(Contract):
    error: ErrorDetail


class Snapshot(Contract):
    snapshot_id: str
    hal_start: date
    hal_end: date
    fx_start: date
    fx_end: date
    display_date: date
    policy: str
    manifest_sha256: str
    live: bool


class Origins(Contract):
    daily: date
    weekly: date
    monthly: date


class Availability(Contract):
    status: str
    reason: str | None = None
    reason_code: str | None = None
    forecast_origin: date | None = None
    model_training_cutoff: date | None = None
    last_observation_date: date | None = None
    fx_observation_date: date | None = None
    fx_available_date: date | None = None
    reference_observations: int | None = None
    output_count: int | None = None


class CatalogProduct(Contract):
    series_id: str
    product_id: str
    product_name: str
    category: str
    unit: str
    cluster_available: bool
    first_observation_date: date
    last_observation_date: date
    observed_record_count: int


class Product(CatalogProduct):
    series_name: str | None
    price_unit: Literal["TL/kg"]
    latest_min_price: Number | None
    latest_max_price: Number | None
    latest_mid_price: Number | None
    forecast_availability: dict[str, str] | None
    full_forecast_available: bool | None
    warnings: list[str]


class ProductList(Contract):
    items: list[Product]
    total: int
    page: int
    page_size: int
    snapshot_id: str


class Category(Contract):
    category_code: str
    category: str
    series_count: int
    product_count: int


class DailyPrice(Contract):
    date: date
    min_price: Number
    max_price: Number
    mid_price: Number


class PeriodPrice(Contract):
    period_start: date
    period_end: date
    mean_min_price: Number
    mean_max_price: Number
    mean_mid_price: Number
    observation_count: int
    coverage: Number


class PriceHistory(Contract):
    series_id: str
    snapshot_id: str
    resolution: Resolution
    unit: Literal["TL/kg"]
    start_date: date
    end_date: date
    snapshot_end: date
    clipped: bool
    missing_days: str
    rows: list[DailyPrice | PeriodPrice]


class Horizon(Contract):
    horizon: int | None
    target_start: date
    target_end: date


class PriceForecast(Horizon):
    predicted_min: Number | None
    predicted_max: Number | None
    predicted_mid: Number | None
    raw_predicted_min: Number | None
    raw_predicted_max: Number | None
    min_status: str
    max_status: str
    midpoint_status: str
    correction_applied: bool
    negative_clipped: bool
    min_max_reordered: bool
    min_model_id: str
    max_model_id: str
    warnings: list[dict]


class DirectionForecast(Horizon):
    reference_start: date | None
    reference_end: date | None
    reference_mid_price: Number | None
    predicted_class_id: Literal[0, 1, 2] | None
    predicted_class: Label | None
    predicted_class_label_tr: str | None
    probabilities: dict[Label, Number] | None
    weighted_decision_scores: dict[Label, Number] | None
    decision_policy_id: str
    model_id: str
    status: str
    reason_code: str | None
    warnings: list[dict]


class ClusterInformation(Contract):
    series_id: str | None = None
    cluster_available: bool
    cluster_id: int | None = None
    cluster_label: str | None = None
    cluster_description: str | None = None
    reference_period_start: date | None = None
    reference_period_end: date | None = None
    clustering_model_id: str | None = None
    features: dict[str, Number | None] | None = None
    status: str
    reason_code: str | None = None


class Model(Contract):
    model_id: str
    algorithm: str
    model_version: str
    model_training_cutoff: date | None
    role: str
    sha256: str


class RegressionGroups(Contract):
    daily: list[PriceForecast]
    weekly: list[PriceForecast]
    monthly: list[PriceForecast]


class DirectionGroups(Contract):
    short_term: list[DirectionForecast]
    weekly: list[DirectionForecast]
    monthly: list[DirectionForecast]


class ProductForecast(Contract):
    schema_version: str
    series_id: str
    status: str
    reason_code: str | None
    product: CatalogProduct
    snapshot: Snapshot
    forecast_origins: Origins
    availability: dict[str, Availability]
    regression: RegressionGroups
    classification: DirectionGroups
    clustering: ClusterInformation
    models: dict[str, Model]
    data_quality: dict
    warnings: list[str]
    price_unit: Literal["TL/kg"]
    generated_at: datetime
    responded_at: datetime
    display_date: date


class RegressionForecast(Contract):
    series_id: str
    resolution: Resolution
    forecast_origin: date
    snapshot_id: str
    price_unit: Literal["TL/kg"]
    rows: list[PriceForecast]
    availability: dict[str, Availability]
    generated_at: datetime
    responded_at: datetime


class DirectionResponse(Contract):
    series_id: str
    snapshot_id: str
    forecast_origins: Origins
    classification: DirectionGroups
    availability: dict[str, Availability]
    generated_at: datetime
    responded_at: datetime


class ForecastAvailability(Contract):
    series_id: str
    snapshot_id: str
    availability: dict[str, Availability]
    full_pairs: dict[Resolution, bool]
    all_regression: bool
    all_classification: bool
    all_supervised: bool
    cluster_available: bool
    all_ml: bool


class MarketSummary(Contract):
    snapshot_id: str
    last_hal_date: date
    forecast_origins: Origins
    series_count: int
    product_count: int
    categories: list[Category]
    full_pairs: dict[Resolution, int]
    short_term_direction: dict[str, int]
    clusters: dict[str, int]
    all_ml: int


class Metadata(Contract):
    api_version: str
    schema_version: str
    snapshot: Snapshot
    hal_rows: int
    fx_currency_records: int
    series_count: int
    product_count: int
    forecast_origins: Origins
    models: dict[str, Model]
    clustering_reference: list[dict[str, date]]
    publication_uncertainty: dict
    limitations: list[str]


class Health(Contract):
    status: str
    api_version: str
    ready: bool
    snapshot_id: str | None
    last_hal_date: date | None
    model_registry: str
    available_models: int
    cache: str
    data_freshness: str
    live: bool
