"""Show current final classification run status without side effects."""
from datetime import datetime, timezone
import json
from pathlib import Path
import psutil

run=Path(__file__).resolve().parents[2]/"classification/runs/final"
try:
    status,identity=[json.loads((run/name).read_text(encoding="utf-8-sig")) for name in ("status.json","process.json")]
except FileNotFoundError:
    print("Nihai sınıflandırma başlangıç kaydı henüz oluşmadı.")
    raise SystemExit(2)
alive=False
try:
    p=psutil.Process(identity["pid"])
    alive=p.is_running() and abs(p.create_time()-identity["creation_epoch"])<.02 and p.cmdline()==identity["cmdline"]
except (psutil.NoSuchProcess,psutil.AccessDenied):
    pass
age=(datetime.now(timezone.utc)-datetime.fromisoformat(status["last_heartbeat"])).total_seconds()
print(f'{status["status"]} | PID {identity["pid"]} | doğrulanan süreç {alive} | heartbeat {age:.0f} sn önce')
print(f'{status["stage"]} | {status["current"] or "—"}')
print(f'{status["completed_base_fits"]}/6 fit | {status["elapsed_seconds"]/60:.1f} dk geçti | {status["remaining_seconds"]/60:.1f} dk kaldı')
print("Bekleyen",", ".join(status["pending"]) or "yok")
print("Rapor",status["report"] if status["report_exists"] else "henüz oluşturulmadı")
if status["last_error"]:
    print("Son hata",status["last_error"])

