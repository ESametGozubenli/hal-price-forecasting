# API

Base URL for local development is http://127.0.0.1:8000. GET /docs opens Swagger and GET /openapi.json returns the schema.

| GET path | Response |
|---|---|
| /api/health | Ready state, active snapshot, cache and data freshness |
| /api/metadata | Forecast origins, model and source metadata |
| /api/products | Filtered product series, search and pagination |
| /api/categories | Category distribution |
| /api/products/{series_id} | Catalogue record and last known price |
| /api/products/{series_id}/history | Historical observed prices, optionally constrained by date range |
| /api/products/{series_id}/forecast | Combined predictions and per-task availability |
| /api/products/{series_id}/forecast/{resolution} | Daily, weekly or monthly price rows and TL/kg unit |
| /api/products/{series_id}/direction | Independent direction predictions |
| /api/products/{series_id}/cluster | Historical product behavior |
| /api/products/{series_id}/availability | Eligibility and produced counts |
| /api/market/summary | Snapshot coverage |
| /api/update/status | Operational status route outside the OpenAPI schema |

Catalogue search accepts search, category, page and page_size. Use the exact URL-encoded series_id returned by the catalogue. When ready assets are missing, the API health endpoint returns 503. Features with insufficient product history may be unavailable even when the service is ready. Optional origins use ISO dates. Route-specific parameters and contract are in app/routes.py and app/schemas.py.

The app reads environment variables from the shell. Use explicit uvicorn host and port flags and set CORS_ALLOWED_ORIGINS to the actual frontend origin. HAL_INTEGRATION_ROOT selects the provisioned artifact root and HAL_INFERENCE_CONFIG can override the snapshot pointer. Frontend URL, proxy and runtime scripts await verification.
