"""Local SQLite cache with content verification and versioned identity."""
from contextlib import closing
from hashlib import sha256
import json
import logging
import sqlite3

logger = logging.getLogger(__name__)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def key_for(identity):
    return sha256(encode(identity).encode()).hexdigest()


def _bad_constant(value):
    raise ValueError(value)


class ForecastCache:
    def __init__(self, path):
        self.path = path

    def get(self, key):
        if not self.path.is_file():
            return None
        try:
            with closing(sqlite3.connect(self.path)) as db:
                record = db.execute("SELECT payload,digest FROM forecasts WHERE key=?", (key,)).fetchone()
            if record is None:
                return None
            raw, digest = record
            if sha256(raw.encode()).hexdigest() != digest:
                return None
            value = json.loads(raw, parse_constant=_bad_constant)
            if value["cache_identity"] != key or not isinstance(value["forecast"], dict):
                return None
            return value["forecast"]
        except (AttributeError, KeyError, TypeError, ValueError, sqlite3.Error):
            logger.warning("Tahmin önbelleği kaydı okunamadı")
            return None

    def put_many(self, rows):
        payloads = []
        for key, forecast in rows:
            raw = encode({"cache_identity": key, "forecast": forecast})
            payloads.append((key, raw, sha256(raw.encode()).hexdigest()))
        if not payloads:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS forecasts (key TEXT PRIMARY KEY, payload TEXT NOT NULL, digest TEXT NOT NULL)")
                db.executemany("INSERT OR REPLACE INTO forecasts VALUES (?, ?, ?)", payloads)
        except (OSError, sqlite3.Error):
            logger.warning("Tahmin önbelleği yazılamadı")
