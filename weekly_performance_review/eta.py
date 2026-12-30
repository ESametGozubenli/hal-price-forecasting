"""Read-only weekly timing tracker. Run after heavy weekly folds complete."""
import ast
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import median

stage = Path(__file__).resolve().parents[1] / "academic_revision/stage_b"
started = {}
finished = set()
wall_times = defaultdict(list)
archive = Counter()
with (stage / "run.log").open(encoding="utf-8", errors="replace") as stream:
    for line in stream:
        match = re.match(r"^(\S+) (START|DONE) (\{[^}]+\})(?: (\S+))?", line)
        if not match:
            continue
        timestamp, action, payload, fit_seconds = match.groups()
        job = ast.literal_eval(payload)
        if not job["task"].startswith("weekly/"):
            continue
        key = job["task"], job["fold"], job["algorithm"]
        when = datetime.fromisoformat(timestamp)
        if action == "START":
            started[key] = when
        elif key not in finished and key in started:
            finished.add(key)
            if fit_seconds != "None":
                wall_times[key[-1]].append((when - started[key]).total_seconds())
            else:
                archive[key[-1]] += 1

queue = json.loads((stage / "experiment_queue.json").read_text(encoding="utf-8"))
remaining = Counter(j["algorithm"] for j in queue if j["task"].startswith("weekly/")
                    and (j["task"], j["fold"], j["algorithm"]) not in finished)
measured = {k: {"n": len(v), "median_seconds": round(median(v)), "max_seconds": round(max(v))}
            for k, v in wall_times.items()}
unmeasured = sorted(set(remaining) - wall_times.keys())
heavy_pending = sorted(k for k in ("random_forest", "extra_trees", "linear_svr", "mlp", "lstm")
                       if remaining[k] and not wall_times.get(k))
print(json.dumps({
    "weekly_completed": len(finished), "remaining_by_algorithm": dict(remaining),
    "reuse_observed": dict(archive), "real_weekly_wall_times": measured,
    "heavy_without_measurement": heavy_pending, "remaining_without_measurement": unmeasured,
    "estimated_hours_for_measured_algorithms_if_all_remaining_fit": round(
        sum(remaining[k] * median(v) for k, v in wall_times.items()) / 3600, 2
    ) if measured else None,
}, indent=2))
