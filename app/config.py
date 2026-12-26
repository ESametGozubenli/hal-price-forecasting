"""Configuration for the local HAL HTTP service."""
import os
from dataclasses import dataclass
from urllib.parse import urlsplit

LOCAL_ORIGINS = tuple(f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in (3000, 5173))


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    log_level: str
    origins: tuple[str, ...]
    snapshot_id: str | None


def settings():
    raw = os.getenv("CORS_ALLOWED_ORIGINS", ",".join(LOCAL_ORIGINS))
    origins = tuple(dict.fromkeys(value.strip() for value in raw.split(",") if value.strip()))
    for origin in origins:
        url = urlsplit(origin)
        if url.scheme not in ("http", "https") or not url.hostname or url.path or url.query or url.fragment or url.username or "*" in origin:
            raise ValueError("CORS_ALLOWED_ORIGINS içinde tam HTTP origin kullanın.")
    return Settings(os.getenv("API_HOST", "127.0.0.1"), int(os.getenv("API_PORT", "8000")),
                    os.getenv("API_LOG_LEVEL", "info"), origins, os.getenv("ACTIVE_SNAPSHOT_ID"))
