"""Hold each local HTTP request on one immutable snapshot generation."""
import asyncio
import hashlib
import logging
import os
from pathlib import Path
from starlette.concurrency import run_in_threadpool
from common.inference import inference_snapshot, integration_runtime as runtime, forecast_service as forecast
from app.service import MLService
from .snapshot import read

log=logging.getLogger(__name__)


def pointer():
    return Path(os.environ.get("HAL_INFERENCE_CONFIG",runtime.ROOT/"configs/integration/inference_snapshot.json")).resolve()


def status_payload():
    path=runtime.ROOT/"reports/automation/automation_status.json"
    report=read(path) if path.is_file() else {}
    fields=("stage","active_snapshot_id","last_successful_update","last_update_attempt","last_update_error_code","next_scheduled_update","sources","heartbeat")
    return {key:report.get(key) for key in fields}


def refresh(app, expected_snapshot):
    original=(runtime.snapshot,runtime.SNAPSHOT,runtime.ARCHIVE_START)
    def clear():
        runtime.catalog.cache_clear()
        runtime.clean_history.cache_clear()
        runtime.generated_history.cache_clear()
        inference_snapshot.fx_grid.cache_clear()
        forecast._snapshot.cache_clear()
        forecast._versions.cache_clear()
    try:
        runtime.reload_snapshot()
        clear()
        ml=MLService(expected_snapshot)
        if ml.cache_state!="VERIFIED":
            raise ValueError("Aday önbelleği eksik")
        app.state.ml=ml
    except Exception:
        runtime.snapshot,runtime.SNAPSHOT,runtime.ARCHIVE_START=original
        clear()
        raise


class SnapshotMiddleware:
    def __init__(self,app,*,root_app,expected_snapshot):
        self.app=app
        self.root_app=root_app
        self.expected_snapshot=expected_snapshot
        self.lock=asyncio.Lock()
        self.failed=None

    async def __call__(self,scope,receive,send):
        if scope["type"]!="http":
            return await self.app(scope,receive,send)
        async with self.lock:
            try:
                raw=pointer().read_bytes()
                revision=hashlib.sha256(raw).hexdigest()
                ml=self.root_app.state.ml
                desired=read(pointer())["manifest_sha256"]
                if revision!=self.failed and (ml is None or ml.snapshot["manifest_sha256"]!=desired):
                    try:
                        await run_in_threadpool(refresh,self.root_app,self.expected_snapshot)
                    except Exception:
                        self.failed=revision
                        log.exception("Snapshot değişimi reddedildi, önceki geçerli nesil sunuluyor")
            except (OSError,ValueError,KeyError):
                log.warning("Snapshot göstergesi okunamadı, önceki geçerli nesil sunuluyor")
            await self.app(scope,receive,send)
