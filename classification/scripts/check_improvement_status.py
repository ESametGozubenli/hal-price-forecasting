"""Read the improvement status without restarting or scanning the training log."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import psutil

script=Path(__file__).resolve()
project=script.parents[2]
run=project/"classification/runs/v2"

def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

try:
    s,p=(load(run/n) for n in ("status.json","process.json"))
except FileNotFoundError:
    print("V2 sürecinin başlangıç kaydı henüz mevcut değil.")
    raise SystemExit(2)
alive=False
try:
    proc=psutil.Process(p["pid"])
    alive=(abs(proc.create_time()-p["creation_epoch"])<.02 and proc.cmdline()==p["cmdline"] and
           proc.is_running() and s["pid"]==p["pid"] and s["run_id"]==p["run_id"])
except (psutil.NoSuchProcess,psutil.AccessDenied):
    pass
age=(datetime.now(timezone.utc)-datetime.fromisoformat(s["last_heartbeat"])).total_seconds()
print(f'V2 {s["status"]} | PID {p["pid"]} | doğrulanan süreç {alive} | son heartbeat {age:.0f} sn önce')
print(f'Aşama {s["stage"]} | görev {s["task"] or "—"} | model {s["algorithm"] or "—"} | fold {s["fold"] or "—"}')
print(f'{s["completed_base_fits"]} temel, {s["internal_fits"]} iç fit | {s["failed_fits"]} başarısız | '
      f'{s["elapsed_seconds"]/60:.1f} dk geçti | {s["remaining_seconds"]/60:.1f} dk kaldı')
if s["status"] in ("RUNNING","INITIALIZING") and (not alive or age>25):
    print("Başlangıç/heartbeat doğrulaması güncel değil.")
if s["best_development"]:
    for r,x in s["best_development"].items():
        print(f'{r} | {x["experiment"]} | CV {x["cv_primary_f1"]:.4f} | ana doğrulama {x["validation_primary_f1"]:.4f}')
if s["last_error"]:
    print("Son hata",s["last_error"])
print("Rapor",s["report"] if s["report_exists"] else "henüz oluşturulmadı")

