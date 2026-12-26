"""HAL REST routes. All model calls go through MLService."""
from datetime import date, datetime
from typing import Annotated
from fastapi import APIRouter, Depends, Path, Query, Request
from fastapi.responses import JSONResponse
from . import schemas as schema
from .errors import ApiError
from .service import API_VERSION, ZONE, flags

MANDALINA = "00189c3f-6126-4c77-bcd3-9390a9e3e745|b1|h2|k5|a1"
Series = Annotated[str, Path(min_length=1, max_length=180, description="HAL seri anahtarı", examples=[MANDALINA])]
router = APIRouter(prefix="/api", responses={
    404: {"model": schema.ErrorResponse}, 422: {"model": schema.ErrorResponse},
    503: {"model": schema.ErrorResponse}, 500: {"model": schema.ErrorResponse},
})


def service(request: Request):
    value = request.app.state.ml
    if value is None:
        raise ApiError(503, "SERVICE_UNAVAILABLE", "Tahmin servisi hazır değil.")
    return value


ML = Annotated[object, Depends(service)]


def origins(
    daily_origin: Annotated[date | None, Query(description="Günlük İstanbul 00.00 başlangıcı")] = None,
    weekly_origin: Annotated[date | None, Query(description="Haftalık İstanbul 00.00 başlangıcı")] = None,
    monthly_origin: Annotated[date | None, Query(description="Aylık başlangıç, ayın ilk günü")] = None,
    snapshot_id: Annotated[str | None, Query(max_length=40, description="İsteğe bağlı etkin snapshot kimliği")] = None,
):
    return dict(daily_origin=daily_origin, weekly_origin=weekly_origin, monthly_origin=monthly_origin, snapshot_id=snapshot_id)


Schedule = Annotated[dict, Depends(origins)]


@router.get("/health", response_model=schema.Health, tags=["Sistem"], summary="Servis ve veri güncelliği")
def health(request: Request):
    ml = request.app.state.ml
    if ml is None:
        return JSONResponse(status_code=503, content=ApiError(503, "SERVICE_UNAVAILABLE", "Tahmin servisi hazır değil.").payload())
    fresh = "STALE" if datetime.now(ZONE).date().isoformat() > ml.origins["daily"] else "SNAPSHOT_ONLY"
    from automation.api_reload import status_payload
    return dict(status="ok", api_version=API_VERSION, ready=True, snapshot_id=ml.snapshot["snapshot_id"],
                active_snapshot_id=ml.snapshot["snapshot_id"], hal_last_observation_date=ml.snapshot["hal_end"],
                fx_last_observation_date=ml.snapshot["fx_end"], forecast_origins=ml.origins, automation=status_payload(),
                last_hal_date=ml.end, model_registry="READY", available_models=ml.count, cache=ml.cache_state,
                data_freshness=fresh, live=False)


@router.get("/products", response_model=schema.ProductList, tags=["Katalog"], summary="Filtreli ve sayfalı ürün kataloğu")
def products(
    ml: ML, category: Annotated[str | None, Query(max_length=80)] = None,
    search: Annotated[str | None, Query(max_length=180)] = None,
    page: Annotated[int, Query(ge=1, le=10000)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 30,
    full_forecast_only: bool = False, cluster_available: bool | None = None,
):
    return ml.list(category, search, page, page_size, full_forecast_only, cluster_available)


@router.get("/categories", response_model=list[schema.Category], tags=["Katalog"], summary="HAL kategori dağılımı")
def categories(ml: ML):
    return ml.categories


@router.get("/products/{series_id}", response_model=schema.Product, tags=["Katalog"], summary="Seri ve son gerçek fiyat")
def product(series_id: Series, ml: ML):
    return ml.product(series_id)


@router.get("/products/{series_id}/history", response_model=schema.PriceHistory, tags=["Katalog"], summary="Gerçek geçmiş fiyatlar ve dönem özeti")
def history(series_id: Series, ml: ML, start_date: date | None = None, end_date: date | None = None,
            resolution: schema.Resolution = "daily"):
    return ml.history(series_id, start_date, end_date, resolution)


@router.get("/products/{series_id}/forecast", response_model=schema.ProductForecast, response_model_exclude_unset=True,
            tags=["Tahmin"], summary="Dokuz model ve sabit kümenin ortak yanıtı")
def forecast(series_id: Series, ml: ML, schedule: Schedule):
    return ml.forecast(series_id, **schedule)


def price_handler(resolution):
    def price(series_id: Series, ml: ML, forecast_origin: date | None = None,
              snapshot_id: Annotated[str | None, Query(max_length=40)] = None):
        output = ml.forecast(series_id, snapshot_id=snapshot_id, **{f"{resolution}_origin": forecast_origin})
        return dict(series_id=series_id, resolution=resolution, forecast_origin=output["forecast_origins"][resolution],
                    snapshot_id=output["snapshot"]["snapshot_id"], price_unit="TL/kg", rows=output["regression"][resolution],
                    availability={k:v for k,v in output["availability"].items() if k in (f"{resolution}_min", f"{resolution}_max")},
                    generated_at=output["generated_at"], responded_at=output["responded_at"])
    return price


for resolution, title in (("daily", "Günlük H1–H7"), ("weekly", "Haftalık H1–H4"), ("monthly", "Aylık H1–H6")):
    router.add_api_route(f"/products/{{series_id}}/forecast/{resolution}", price_handler(resolution), methods=["GET"],
                         name=f"{resolution}_price_forecast", summary=f"{title} fiyat tahmini", tags=["Tahmin"],
                         response_model=schema.RegressionForecast, response_model_exclude_unset=True)


@router.get("/products/{series_id}/direction", response_model=schema.DirectionResponse, response_model_exclude_unset=True,
            tags=["Tahmin"], summary="Bağımsız kısa vadeli, haftalık ve aylık yön")
def direction(series_id: Series, ml: ML, schedule: Schedule):
    output = ml.forecast(series_id, **schedule)
    return dict(series_id=series_id, snapshot_id=output["snapshot"]["snapshot_id"], forecast_origins=output["forecast_origins"],
                classification=output["classification"], availability={k:v for k,v in output["availability"].items() if k.endswith("_direction")},
                generated_at=output["generated_at"], responded_at=output["responded_at"])


@router.get("/products/{series_id}/cluster", response_model=schema.ClusterInformation, tags=["Tahmin"], summary="Sabit tarihsel K-Means kaydı")
def cluster(series_id: Series, ml: ML):
    ml.product(series_id)
    return ml.engine.get_product_cluster(series_id)


@router.get("/products/{series_id}/availability", response_model=schema.ForecastAvailability, response_model_exclude_unset=True,
            tags=["Tahmin"], summary="Model bazlı uygunluk ve ortak kapsam")
def availability(series_id: Series, ml: ML, schedule: Schedule):
    output = ml.forecast(series_id, **schedule)
    states = output["availability"]
    return dict(series_id=series_id, snapshot_id=output["snapshot"]["snapshot_id"], availability=states,
                **flags(states, output["clustering"]["cluster_available"]))


@router.get("/market/summary", response_model=schema.MarketSummary, tags=["Piyasa"], summary="Anlık görüntüye ait piyasa kapsamı")
def market(ml: ML):
    if ml.summary is None:
        raise ApiError(503, "MARKET_SUMMARY_UNAVAILABLE", "Piyasa özeti için etkin snapshot önbelleği eksik.")
    return ml.summary


@router.get("/metadata", response_model=schema.Metadata, tags=["Sistem"], summary="Kaynak, model ve veri sınırları")
def metadata(ml: ML):
    return ml.metadata()
