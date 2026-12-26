"""Read current hardware availability and sample peak process and GPU memory."""
import csv
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
from threading import Event,Thread

import psutil


def gpu_memory():
    command=["nvidia-smi","--query-gpu=memory.total,memory.free","--format=csv,noheader,nounits"]
    try:
        output=subprocess.check_output(command,text=True,timeout=4,stderr=subprocess.DEVNULL)
        row=next(csv.reader(output.splitlines()))
        return {"vram_total_mib":int(row[0]),"vram_free_mib":int(row[1])}
    except (OSError,subprocess.SubprocessError,StopIteration,ValueError,IndexError):
        return {"vram_total_mib":None,"vram_free_mib":None}


def snapshot(path,*,gpu=False):
    return {"ram_available_bytes":psutil.virtual_memory().available,
            "disk_free_bytes":shutil.disk_usage(Path(path)).free,
            **(gpu_memory() if gpu else {})}


def check_budget(measured,limits,device,*,estimated_dense_bytes=0):
    if measured["ram_available_bytes"]-estimated_dense_bytes < limits["min_available_ram_gib"]*2**30:
        raise RuntimeError("RAM güvenlik eşiği, giriş ve geçici matris tahminiyle aşılıyor")
    if measured["disk_free_bytes"] < limits["min_free_disk_gib"]*2**30:
        raise RuntimeError("Disk güvenlik eşiğinin altında")
    if device!="cpu" and (measured.get("vram_free_mib") is None
                          or measured["vram_free_mib"]<limits["min_free_vram_mib"]):
        raise RuntimeError("GPU belleği ölçülemedi veya güvenlik eşiğinin altında")


@contextmanager
def monitor(gpu=False):
    process=psutil.Process()
    done=Event()
    result={"peak_rss_bytes":process.memory_info().rss,"peak_gpu_used_mib":None}
    def sample():
        while not done.is_set():
            result["peak_rss_bytes"]=max(result["peak_rss_bytes"],process.memory_info().rss)
            if gpu:
                info=gpu_memory()
                if info["vram_free_mib"] is not None:
                    used=info["vram_total_mib"]-info["vram_free_mib"]
                    result["peak_gpu_used_mib"]=max(result["peak_gpu_used_mib"] or 0,used)
            done.wait(.5)
    thread=Thread(target=sample,daemon=True)
    thread.start()
    try:
        yield result
    finally:
        done.set()
        thread.join()
        result["peak_rss_bytes"]=max(result["peak_rss_bytes"],process.memory_info().rss)
