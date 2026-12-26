"""Inspect the configured CV plan without fitting or reading training datasets."""
import argparse
import json

from common.training.model_registry import REGISTRY
from common.training.training_runner import _config


def execution_plan(resolutions, *, include_conditional=False, finalists=None):
    rows=[]
    for name,resolution in resolutions.items():
        if resolution.get("enabled") is False:
            continue
        folds=len(resolution["date_policy"]["folds"])
        for task,policy in resolution["tasks"].items():
            if policy.get("enabled") is False:
                continue
            targets=("minimum","maximum") if task=="regression" else ("direction",)
            for target in targets:
                chosen=(finalists or {}).get((name,task,target))
                if chosen is not None and (len(set(chosen))!=2 or len(chosen)!=2
                                           or not set(chosen)<=REGISTRY[task].keys()):
                    raise ValueError("Dış etken için iki doğrulanmış finalist gerekli")
                for group,details in policy["external_experiments"].items():
                    status=details["status"]
                    if status!="eligible" and not (include_conditional and status=="conditional"):
                        continue
                    if group!="E0" and chosen is None and not include_conditional:
                        continue
                    count=len(REGISTRY[task]) if group=="E0" else len(chosen) if chosen is not None else 2
                    rows.append(dict(resolution=name,task=task,target=target,group=group,
                                     fold_count=folds,algorithm_count=count,planned_fits=folds*count,
                                     algorithm_names=list(REGISTRY[task]) if group=="E0" else chosen,
                                     status=status))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-conditional",action="store_true")
    args=parser.parse_args()
    resolutions={name:_config(f"{name}_config") for name in ("daily","weekly","monthly")}
    rows=execution_plan(resolutions,include_conditional=args.include_conditional)
    print(json.dumps(dict(planned_fits=sum(row["planned_fits"] for row in rows),experiments=rows),indent=2))


if __name__=="__main__":
    main()
