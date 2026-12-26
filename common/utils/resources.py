"""Read installed versions and measure local training resource usage."""
from importlib.metadata import version
import platform
import sys

import psutil


PACKAGES = ("scikit-learn","pandas","numpy","xgboost","lightgbm","catboost","joblib","pyarrow")


def versions():
    return {"python":platform.python_version(),**{name:version(name) for name in PACKAGES}}


def resources(path="."):
    memory = psutil.virtual_memory()
    return dict(os=platform.platform(),executable=sys.executable,logical_cores=psutil.cpu_count(),
                physical_cores=psutil.cpu_count(logical=False),ram_total_bytes=memory.total,
                ram_available_bytes=memory.available,disk_free_bytes=psutil.disk_usage(path).free)


def process_usage():
    process = psutil.Process()
    cpu = process.cpu_times()
    return {"rss_bytes":process.memory_info().rss,"cpu_seconds":cpu.user+cpu.system}
