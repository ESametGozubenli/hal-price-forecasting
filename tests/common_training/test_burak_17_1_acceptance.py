import importlib.util
from pathlib import Path
import sys

import pytest

from common.data.dataset import DatasetSchema
from common.data.regression_acceptance import guard_observation_thresholds,guard_training_request
from common.training.training_runner import _approve


ALTERNATIVES=[{"minimum":3},{"minimum":5},{"min_coverage":.3},{"min_coverage":.5},{"min_coverage":.6}]


@pytest.mark.parametrize("threshold",ALTERNATIVES)
def test_test_observation_alternatives_blocked_in_all_entrypoints(threshold):
    from common.training.cli import config_for
    from common.data import regression_acceptance
    # The CLI and training runner use the same fail-closed gate; validation is performed
    # before any delivered row can be loaded or assessed.
    from common.training import cli
    from unittest.mock import patch

    with pytest.raises(ValueError,match="ana gözlem"):
        guard_observation_thresholds("test",**threshold)
    with pytest.raises(ValueError,match="ana gözlem"):
        guard_training_request({"evaluation":"final_test",**threshold})
    schema=DatasetSchema("weekly","regression","label",("horizon",),())
    with pytest.raises(ValueError,match="ana gözlem"):
        _approve({"evaluation":"final_test",**threshold},schema)
    with patch.object(cli,"_config",return_value={"tasks":{"regression":{"eligibility":{}}}}):
        item={"resolution":"weekly","task":"regression","target_type":"minimum",
              "groups":{"E0":threshold}}
        with pytest.raises(ValueError,match="ana gözlem"):
            config_for(item,"E0","linear","test",False)


@pytest.mark.parametrize("threshold",ALTERNATIVES)
def test_main_local_package_adapter_rejects_alternative_before_read(threshold):
    project=Path(__file__).resolve().parents[2]
    folder=project/"regression/scripts/burak_17_1"
    if not folder.exists():
        folder=project/"local"
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location("burak_adapter_test",folder/"integrate.py")
    module=importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        for split,fit in (("test",None),("train","test_refit")):
            with pytest.raises(ValueError,match="ana gözlem"):
                next(module.local_batches(Path("missing-delivery"),"weekly",
                                          split=split,fit_for=fit,**threshold))
    finally:
        sys.path.remove(str(folder))


def test_main_observation_rules_remain_allowed():
    guard_observation_thresholds("test",minimum=4,min_coverage=.4)
    for threshold in ALTERNATIVES:
        guard_observation_thresholds("validation",**threshold)


def test_cli_passes_pilot_limit_and_selection_cutoff(monkeypatch):
    from common.training import cli

    monkeypatch.setattr(cli,"_config",lambda _:{"tasks":{"regression":{"eligibility":{}}}})
    configured={"schema":{"resolution":"daily","task":"regression","target":"label",
                          "numeric":["horizon"],"categorical":[]},"data_version":"test",
                "baseline_column":"naive","seasonal_baseline_column":"seasonal"}
    item={"task":"regression","resolution":"daily","target_type":"minimum","groups":{"E0":configured},
          "pilot_row_limit":12000,"cv_selection_cutoff":"2024-10-26"}
    pilot=cli.config_for(item,"E0","linear","pilot",False)
    cv=cli.config_for(item,"E0","linear","e0",False)
    assert pilot["pilot_row_limit"]==12000 and "pilot_row_limit" not in cv
    assert cv["development_selection_cutoff"]=="2024-10-26"
