"""FastAPI entry point for the local HAL inference API."""
from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .config import settings
from .errors import ApiError
from .routes import MANDALINA, router
from .service import API_VERSION, MLService

logger = logging.getLogger(__name__)


def create_app(config=None):
    config = config or settings()

    @asynccontextmanager
    async def lifespan(app):
        app.state.ml = None
        try:
            app.state.ml = MLService(config.snapshot_id)
        except Exception:
            logger.exception("HAL tahmin servisi başlangıç doğrulamasından geçemedi")
        yield
        app.state.ml = None

    app = FastAPI(title="HAL Fiyat Tahmini API", version=API_VERSION, lifespan=lifespan,
                  description="Sürümlü HAL anlık görüntüsünden fiyat, bağımsız yön ve sabit küme sonuçları.", redoc_url=None)
    app.state.ml = None
    app.add_middleware(CORSMiddleware, allow_origins=list(config.origins), allow_methods=["GET", "OPTIONS"],
                       allow_headers=["Accept", "Content-Type"], allow_credentials=False)

    async def render(request: Request, error: ApiError):
        return JSONResponse(status_code=error.status, content=error.payload())

    app.add_exception_handler(ApiError, render)

    @app.exception_handler(RequestValidationError)
    async def validation(request, error):
        details = [{"field": ".".join(str(f) for f in e["loc"]), "type": e["type"]} for e in error.errors()]
        return await render(request, ApiError(422, "INVALID_REQUEST", "İstek parametreleri geçersiz.", details))

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        return await render(request, ApiError(error.status_code, "NOT_FOUND" if error.status_code == 404 else "HTTP_ERROR",
                                              "İstenen API kaynağı bulunamadı." if error.status_code == 404 else "HTTP isteği işlenemedi."))

    @app.exception_handler(Exception)
    async def unexpected(request, error):
        logger.error("HAL API işlemi başarısız", exc_info=error)
        return await render(request, ApiError(500, "INTERNAL_ERROR", "Beklenmeyen servis hatası."))

    app.include_router(router)
    from automation.api_reload import SnapshotMiddleware, status_payload
    app.add_middleware(SnapshotMiddleware,root_app=app,expected_snapshot=config.snapshot_id)

    @app.get("/api/update/status",tags=["Sistem"],summary="Sandbox otomasyon durumu",include_in_schema=False)
    def automation_status():
        return status_payload()
    base_openapi = app.openapi

    def openapi():
        doc = base_openapi()
        ml = app.state.ml
        if ml is not None and MANDALINA in ml.products:
            key = ml.engine._cache_key(MANDALINA, ml.engine._origin_options({}))
            cached = ml.cache.get(key)
            if cached is not None:
                product_path = "/api/products/{series_id}"
                item = cached["regression"]["daily"][0]
                samples = {
                    product_path: ml.product(MANDALINA),
                    product_path+"/forecast/daily": {
                        "series_id": MANDALINA, "resolution":"daily",
                        "snapshot_id": ml.snapshot["snapshot_id"], "forecast_origin": ml.origins["daily"],
                        "price_unit":"TL/kg", "rows":[item],
                        "availability": {k:cached["availability"][k] for k in ("daily_min","daily_max")},
                        "generated_at": cached["generated_at"], "responded_at": cached["generated_at"]
                    },
                }
                for route, value in samples.items():
                    doc["paths"][route]["get"]["responses"]["200"]["content"]["application/json"]["example"] = value
        return doc

    app.openapi = openapi
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    config = settings()
    uvicorn.run(app, host=config.host, port=config.port, log_level=config.log_level)

