"""Win32 detached weekly-only queue, using the stopped worker's shared lock."""
from collections import Counter
import gc
import json
import msvcrt
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from threading import Event, Lock, Thread
from time import perf_counter
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "academic_revision"))
import run_e0_regression as base
from common.training.checkpoints import Journal
from operations import atomic_json
from weekly_acceleration import CACHE, ENABLED
from weekly_archive import archive_index, verify_candidate
from weekly_fit import fit_one

OUT = HERE / "weekly_run_v2"
STATUS = OUT / "training_progress.json"
HEAVY = {"random_forest","extra_trees","linear_svr","mlp","lstm"}
PLANNING_MIN = {"linear":14,"random_forest":34,"extra_trees":54,"xgboost":5,"lightgbm":6,
                "catboost":7,"ridge":2,"linear_svr":25,"mlp":34,"lstm":28}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def log(*values):
    print(base.now(), *values, flush=True)


def compile_plan():
    stopped = read(base.WORK/"training_progress.json")
    proof = read(HERE/"STOP_INTEGRITY.json")
    base.require(stopped["state"] == "INTERRUPTED" and stopped["completed"] == proof["completed"] == 120
                 and proof["status"] == "PASS" and proof["files_hashed"] == 571 and stopped["current"] is None,
                 "Stopped snapshot is inconsistent")
    acceptance = read(base.WORK/"acceptance.json")
    base.require(acceptance["status"]=="PASS", "Canonical acceptance missing")
    for name, expected in acceptance["canonical_hashes"].items():
        base.require(base.sha(base.BASE/name)==expected, f"Canonical source changed: {name}")
    frozen = read(base.WORK/"experiment_queue.json")
    original = base.plan(acceptance)
    base.require(frozen==original, "Frozen E0 provenance mismatch")
    weekly = [item for item in frozen if item["resolution"]=="weekly"]
    base.require(len(weekly)==60 and len({(j["target"], j["algorithm"], j["fold"]) for j in weekly})==60,
                 "Invalid weekly coverage")
    signatures = {name:base.sha(HERE/name) for name in
                  ("weekly_worker.py","weekly_fit.py","weekly_archive.py","weekly_acceleration.py","acceleration_candidate.py")}
    return sorted([item | {"weekly_execution_sha256":signatures} for item in weekly],
                  key=lambda j:(j["fold"], list(base.ALGORITHMS["regression"]).index(j["algorithm"]), j["target"]))


def summarize(records):
    rows = []
    for meta in records:
        row = {"task":meta["task"], "algorithm":meta["algorithm"], "fold":meta["fold"],
               "device":meta["actual_device"], "reused":meta["reused"]}
        for scope in ("full","selection"):
            for key in ("mae","rmse","r2","macro_mae","primary"):
                row[f"{scope}_{key}"] = meta["metrics"][scope][key]
        rows.append(row)
    if not rows:
        return
    frame = base.pd.DataFrame(rows)
    temporary = OUT/"cv_summary.tmp"
    aggregate = frame.groupby(["task","algorithm","device"])[
        [c for c in frame if c.startswith(("full_","selection_"))]].agg(["mean","std","count"])
    aggregate.to_csv(temporary)
    temporary.replace(OUT/"cv_summary.csv")


def run(jobs):
    from weekly_archive import verify_fold
    import psutil
    plan_path = OUT/"experiment_queue.json"
    if plan_path.exists():
        base.require(read(plan_path)==jobs, "Weekly queue changed")
    else:
        atomic_json(plan_path,jobs)
    ENABLED.update(read(HERE/"WEEKLY_TECHNICAL.json")["enabled"])
    candidates = archive_index()
    preflight = {(j["task"].split("/")[-1],j["algorithm"],j["fold"]):j["checks"]
                 for j in read(HERE/"ARCHIVE_PREFLIGHT.json")}
    state = {"pid":os.getpid(),"started":base.now(),"state":"RUNNING","planned":180,"completed":120,
             "weekly_planned":60,"weekly_completed":0,"current":None,"failed":0,"blocked":0,"reused":53,
             "weekly_reused":0,"weekly_new":0,"weekly_archive_verified":0,"weekly_archive_rejected":0,
             "weekly_archive_pending":24,"resources":{}}
    finished = Event()
    publication = Lock()
    process = psutil.Process()
    def publish():
        with publication:
            state["resources"] = {"process_rss_bytes":process.memory_info().rss,
                                  "system_available_bytes":psutil.virtual_memory().available,
                                  "process_cpu_percent":process.cpu_percent()}
            atomic_json(STATUS,state | {"heartbeat":base.now()})
    def pulse():
        while not finished.wait(15):
            publish()
    thread = Thread(target=pulse,daemon=True)
    publish()
    thread.start()
    results, measured, timings = [], {}, {}
    archive_report = {}
    try:
        audit_first = [j for j in jobs if (j["target"],j["algorithm"],j["fold"]) in candidates]
        other_jobs = [j for j in jobs if (j["target"],j["algorithm"],j["fold"]) not in candidates]
        # Prioritize full eligibility audit; rejected candidates still get
        # exactly one ordinary fit under the frozen recipe.
        for job in audit_first + other_jobs:
            if (OUT/"stop.request").exists():
                state["state"] = "INTERRUPTED"
                break
            key = job["target"], job["algorithm"], job["fold"]
            label = f"{job['task']}/{job['algorithm']}/{job['fold']}"
            journal = Journal(OUT/"fits",job)
            previous = journal.completed()
            if previous:
                meta = read(previous/"metadata.json")
                if key in candidates:
                    archive_report[label] = {"reused":meta["reused"],"reason":meta["archive_reason"]}
            else:
                state["current"] = {k:job[k] for k in ("algorithm","task","fold","device")}
                publish()
                start = perf_counter()
                log("START", label, job["device"])
                try:
                    prediction, reason = verify_candidate(job,candidates,preflight)
                    if key in candidates:
                        archive_report[label] = {"reused":prediction is not None,"reason":reason}
                        atomic_json(OUT/"archive_decisions.json",archive_report)
                    try:
                        fit_one(job,journal,prediction,reason)
                    except (RuntimeError,MemoryError) as error:
                        message = str(error).lower()
                        gpu_resource = job["device"]=="cuda:0" and any(
                            word in message for word in ("out of memory","belleği","cuda_error_out_of_memory",
                                                          "memory allocation","gpu memory"))
                        if not gpu_resource or journal.completed():
                            raise
                        log("GPU_RESOURCE_CPU_FALLBACK",label,str(error))
                        CACHE.entries.clear()
                        gc.collect()
                        import torch
                        torch.cuda.empty_cache()
                        os.environ["HAL_WEEKLY_CPU"] = "1"
                        try:
                            # Preserve the frozen numerical recipe; device strata remain separate in reports.
                            fit_one(job | {"device":"cpu"},journal,None,reason)
                        finally:
                            os.environ.pop("HAL_WEEKLY_CPU",None)
                    meta = read(journal.completed()/"metadata.json")
                    timings[label] = perf_counter()-start
                    log("DONE",label,meta["fit_seconds"],meta["actual_device"],"reused",meta["reused"])
                except Exception as error:
                    traceback.print_exc()
                    if not journal.completed():
                        journal.write("FAILED",error=str(error))
                    CACHE.entries.clear()
                    state["failed"] += 1
                    publish()
                    continue
            results.append(meta)
            if not meta["reused"]:
                measured.setdefault(job["algorithm"],[]).append(timings.get(label,meta["fit_seconds"]))
            state["weekly_completed"] = len(results)
            state["completed"] = 120 + len(results)
            state["weekly_reused"] = sum(item["reused"] for item in results)
            state["weekly_new"] = len(results)-state["weekly_reused"]
            state["reused"] = 53+state["weekly_reused"]
            state["weekly_archive_verified"] = sum(row["reused"] for row in archive_report.values())
            state["weekly_archive_rejected"] = len(archive_report)-state["weekly_archive_verified"]
            state["weekly_archive_pending"] = 24-len(archive_report)
            if HEAVY <= measured.keys():
                pending = Counter(j["algorithm"] for j in jobs if not any(
                    (m["task"],m["algorithm"],m["fold"])==(j["task"],j["algorithm"],j["fold"]) for m in results))
                estimate = sum(n*(median(measured[k]) if k in measured else PLANNING_MIN[k]*60)
                               for k,n in pending.items())/3600
                state["eta_hours_no_further_reuse"] = round(estimate,2)
                if estimate > 24 and not state.get("over_24_hours"):
                    log("ETA_OVER_24H","Keep data and algorithms; review observed loader/cache hit rate and thread headroom")
                    state["over_24_hours"] = True
            summarize(results)
            publish()
        if state["state"]=="RUNNING":
            state["state"] = "COMPLETED" if len(results)==60 else "FINISHED_WITH_OPEN_FOLDS"
        if len(results)==60:
            atomic_json(OUT/"completion.json",{"status":"PASS","total":180,"weekly":60,
                        "protected_prior_report_sha256":base.sha(HERE/"STOP_INTEGRITY.json"),
                        "weekly_reused":state["weekly_reused"], "weekly_new":state["weekly_new"],
                        "cache_hits":sum(bool(row["cache_hit"]) for row in results),
                        "device_counts":dict(Counter(row["actual_device"] for row in results)),
                        "next_stage":"AWAIT_USER_APPROVAL"})
    except BaseException as error:
        state["state"] = "FAILED"
        state["error"] = str(error)
        raise
    finally:
        finished.set()
        thread.join()
        state["current"] = None
        publish()


def worker():
    # Existing legacy worker needs the same OS-level lock. Keep stop.request intact.
    with (base.WORK/"run.lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        base.require((base.WORK/"stop.request").exists(),"Legacy worker not fenced by stop request")
        run(compile_plan())


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    action=sys.argv[1]
    if action=="worker":
        worker()
    elif action in {"launch","resume"}:
        if action=="resume":
            # The launcher never clears the legacy stop flag.
            with (base.WORK/"run.lock").open("r+b") as lock:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                (OUT/"stop.request").unlink(missing_ok=True)
        with (OUT/"run.log").open("ab") as file:
            child=subprocess.Popen([sys.executable,"-B",__file__,"worker"],stdin=subprocess.DEVNULL,
                                   stdout=file,stderr=subprocess.STDOUT,cwd=HERE,
                                   creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
        print(child.pid)
    elif action=="stop":
        (OUT/"stop.request").touch()
    elif action=="status":
        print(STATUS.read_text(encoding="utf-8"))
    else:
        raise ValueError("Unknown action")
