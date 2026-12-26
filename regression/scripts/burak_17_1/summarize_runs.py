"""Summarize verified E0 folds and comparable finalists without fitting."""
import argparse
import json
from pathlib import Path

import pandas as pd
from common.training.cli import result_files,scores_for
from common.training.selection import rank_candidates
from reproduction import sha


def summarize(manifest_path,journal,output):
    manifest=json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    fits=[]
    for state_file in sorted(journal.glob("*/status.json")):
        state=json.loads(state_file.read_text(encoding="utf-8"))
        key=state["identity"]
        if key.get("stage") not in {"e0","pilot"}: continue
        row=dict((x,key[x]) for x in ("stage","resolution","task","target_type","algorithm","fold","device"))
        row.update(status=state["status"],error=state.get("error"),experiment_id=state["experiment_id"])
        if state["status"]=="COMPLETED":
            path=state_file.parent/state["attempt"]
            if any(sha(path/name)!=hash for name,hash in state["files"].items()):
                raise ValueError("Tamamlanan fold dosyası değişmiş")
            m=json.loads((path/"metadata.json").read_text(encoding="utf-8"))
            fields=("seconds_fit","preprocessing_seconds","prediction_seconds","load_seconds","model_bytes",
                    "training_rows","evaluation_rows","late_targets_filtered","fit_cutoff")
            row.update({x:m.get(x) for x in fields})
            row.update(m["peak_resources"])
            row.update({x:m["metrics"].get(x) for x in ("mae","rmse","r2","macro_mae","micro_mae","equal_horizon_macro_mae")})
            for baseline,score in m["metrics"].items():
                if baseline in {"reference_comparison","seasonal_comparison"}:
                    row[f"{baseline}_mae"]=score["baseline"]["mae"]
                    row[f"{baseline}_coverage"]=score["baseline_coverage"]
        fits.append(row)
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(fits).to_csv(output/"fold_results.csv",index=False,encoding="utf-8-sig")
    e0=pd.DataFrame(fits)
    if not e0.empty:
        eligible=e0.loc[e0.stage.eq("e0") & e0.status.eq("COMPLETED")]
        metrics=[x for x in ("mae","rmse","r2","macro_mae","micro_mae","equal_horizon_macro_mae",
                              "reference_comparison_mae","seasonal_comparison_mae") if x in eligible]
        totals=[]
        for keys,group in eligible.groupby(["resolution","target_type","algorithm"]):
            for field in metrics:
                values=pd.to_numeric(group[field],errors="coerce").dropna()
                totals.append(dict(resolution=keys[0],target=keys[1],algorithm=keys[2],metric=field,
                                   folds=len(values),mean=values.mean(),std=values.std(ddof=0)))
        pd.DataFrame(totals).to_csv(output/"e0_fold_aggregates.csv",index=False,encoding="utf-8-sig")
    finalist_rows=[]
    for item in manifest["tasks"]:
        entries=result_files(journal,item,{"e0"})
        complete=[rows for rows in entries.values() if len(rows)==3]
        if len(complete)<2:
            continue
        scores,_,_=scores_for(entries,item,item["cv_selection_cutoff"],require_folds=True)
        for rank,name in enumerate(rank_candidates(scores,"regression",resource_tiebreak=False),1):
            v=scores[name]
            finalist_rows.append(dict(resolution=item["resolution"],target=item["target_type"],rank=rank,
                               algorithm=name.split("|")[1],primary=v["primary"],fold_std=v["std"],n=v["n"],
                               cutoff=item["cv_selection_cutoff"],max_label_available=v["max_available_at"],
                               complete_algorithms=len(complete),finalist=rank<=2,
                               baselines=json.dumps(v["baselines"],ensure_ascii=False)))
    pd.DataFrame(finalist_rows).to_csv(output/"e0_selection.csv",index=False,encoding="utf-8-sig")
    series=pd.DataFrame(fits)
    if not series.empty:
        print(series.groupby(["stage","status"]).size().to_string())
    print("Finalist/sıralama satırları:",len(finalist_rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("manifest","journal","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    summarize(args.manifest,args.journal,args.output)

