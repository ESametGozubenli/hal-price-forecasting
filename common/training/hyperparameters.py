"""Versioned start parameters for every supported estimator."""
import json
from pathlib import Path

from common.training.model_registry import REGISTRY

CONFIG = Path(__file__).resolve().parents[2]/"configs/model_hyperparameters.json"


def profiles():
    return json.loads(CONFIG.read_text(encoding="utf-8-sig"))


def settings(task,algorithm,*,device=None,pilot=False,variant=0):
    if algorithm not in REGISTRY.get(task,{}):
        raise ValueError("Görev için bilinmeyen algoritma")
    config=profiles()
    profile=config["models"][algorithm]
    device=device or profile["device"]
    if device not in {profile["device"],profile.get("fallback")}:
        raise ValueError("Algoritma için cihaz onaylı değil")
    if type(variant) is not int or not 0<=variant<=len(profile["tuning"]) or (pilot and variant):
        raise ValueError("Geçersiz sınırlı parametre adayı")
    params={**profile.get("common",{}),**profile[task]}
    if variant:
        candidate=profile["tuning"][variant-1]
        if all(params.get(k)==v for k,v in candidate.items()):
            raise ValueError("Başlangıç parametresi tekrar edilemez")
        params.update(candidate)
    if pilot:
        params.update(profile["pilot"])
    if algorithm=="catboost" and task=="regression" and device=="cuda:0":
        # GPU early-stops on native RMSE. Project selection remains external MAE.
        params["eval_metric"]="RMSE"
    return dict(model_params=params,device=device,random_state=config["seed"],n_jobs=profile["n_jobs"],
                preprocessing=profile.get("preprocessing",{}),parameter_version=config["version"],
                variant=variant,pilot=pilot)
