"""Local acceptance guard for source loader and real training requests."""
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

SCOPE="burak_17_1_regression_e0_development"


def require_scoped_approval(name,task,stage,explicit):
    path=Path(__file__).resolve().parents[2]/"configs/burak_17_1_training_scope.json"
    if name!=SCOPE or task!="regression" or stage not in {"pilot","e0","validation","selection","test","deployment"} or explicit is not True:
        raise PermissionError("Kapsamlı onay yalnız Burak 17.1 regresyon E0 pilot ve CV fitlerini kapsar")
    approval=json.loads(path.read_text(encoding="utf-8-sig"))
    if approval.get("id")!=SCOPE or not approval.get("enabled") or stage not in approval["stages"]:
        raise PermissionError("Burak 17.1 pilot/E0 onay kaydı kapalı")
    return approval



def guard_observation_thresholds(split,minimum=None,min_coverage=None):
    if split not in {"test","final_test","test_refit"}:
        return
    try:
        standard=(minimum is None or Decimal(str(minimum))==Decimal("4")) and (
            min_coverage is None or Decimal(str(min_coverage))==Decimal("0.4"))
    except InvalidOperation:
        standard=False
    if not standard:
        raise ValueError("Kronolojik test ve test refit yalnız ana gözlem eşiklerini kabul eder")


def guard_training_request(config):
    observations=config.get("observation_rule",{})
    guard_observation_thresholds(config.get("evaluation"),
        config.get("minimum",observations.get("target_days")),
        config.get("min_coverage",observations.get("target_coverage")))
