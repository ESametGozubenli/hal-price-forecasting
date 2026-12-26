"""Audit projected tables and create the narrowly scoped E0 approval configuration."""
import json
from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq
from common.data.dataset import DatasetSchema,select_features,validate
from common.data.contracts import require_aligned
from common.splitting.temporal import validate_windows
from reproduction import sha
from integrate import write,doc


def audit_tables(table_root):
    manifest=doc(table_root,"training_manifest.json")
    summaries=[]
    for resolution in ("daily","weekly","monthly"):
        tasks=[t for t in manifest["tasks"] if t["resolution"]==resolution]
        path=table_root/f"{resolution}.parquet"
        required={target["target_type"]:{group:DatasetSchema(**entry["schema"]) for group,entry in target["groups"].items()}
                  for target in tasks}
        file=pq.ParquetFile(path)
        for groups in required.values():
            for schema in groups.values():
                schema.check()
                if not set(schema.required)<=set(file.schema_arrow.names):
                    raise ValueError(f"Eksik ana proje alanı: {resolution}/{schema.target}")
        full=required["minimum"]["E3"]
        alt=required["maximum"]["E3"]
        all_columns=list(dict.fromkeys([*full.required,*alt.required]))
        seen=0
        dataset_sha=sha(path)
        if any(entry["dataset_sha256"]!=dataset_sha for task in tasks for entry in task["groups"].values()):
            raise ValueError("Yerel Parquet SHA-256 uyuşmazlığı")
        for batch in file.iter_batches(batch_size=50000,columns=all_columns):
            raw=batch.to_pandas()
            frame=validate(raw,full)
            validate_windows(frame,full)
            if not raw[alt.target].ge(frame[full.target]).all():
                raise ValueError("Min maks fiyat sırası bozuk")
            for task,groups in required.items():
                for schema in groups.values():
                    X=select_features(raw,schema)
                    require_aligned(X,raw[schema.target])
                    if list(X)!=list(schema.features):
                        raise ValueError("Model izin listesi sırası uyuşmuyor")
            seen+=len(frame)
        for task,groups in required.items():
            for group,schema in groups.items():
                summaries.append(dict(resolution=resolution,target=task,experiment=group,rows=seen,
                                      features=len(schema.features),missing=0,forbidden=0))
        print(resolution,seen,flush=True)
    pd.DataFrame(summaries).to_csv(table_root/"integration_audit.csv",index=False)


def configurations(root,table_root,package):
    manifest=doc(table_root,"training_manifest.json")
    source=doc(table_root,"source_identity.json")
    fit=doc(package,"fit_config.json")
    for resolution in ("daily","weekly","monthly"):
        path=root/f"{resolution}_config.json"
        cfg=doc(root,path.name)
        entry=next(t for t in manifest["tasks"] if t["resolution"]==resolution)["groups"]["E0"]
        schema=entry["schema"]
        r=cfg["tasks"]["regression"]
        r.update(status="approved",dataset_sha256=entry["dataset_sha256"],feature_allowlist=schema["feature_order"],
                 numeric_features=schema["numeric"],categorical_features=schema["categorical"],
                 final_selection_approved=False)
        r["data_contract"].update(status="approved",version=entry["feature_contract_version"],
            hal_source_sha256=source["hal_source_sha256"],common_source_sha256=source["history_hashes"][resolution],
            counterpart_source_sha256=None,eligibility_columns=schema["observation_columns"],
            membership_columns=schema["membership_columns"],monthly_origin_policy=schema["monthly_origin_policy"])
        cuts=fit[resolution]
        for fold in cfg["date_policy"]["folds"]:
            fold["cutoff"]=cuts["cv_"+fold["name"]]["model_fit_date"]
        cfg["date_policy"]["validation"]["cutoff"]=cuts["final_validation"]["model_fit_date"]
        cfg["date_policy"]["final_test"]["cutoff"]=cuts["test_refit"]["model_fit_date"]
        write(path,cfg)
    write(root/"burak_17_1_training_scope.json",dict(
        id="burak_17_1_regression_e0_development",enabled=True,stages=["pilot","e0"],
        datasets={t["resolution"]:t["groups"]["E0"]["dataset_sha256"] for t in manifest["tasks"]},
        source_archive_sha256="cdc69114bc7f7fda9dd5b8ef2ebb2aef38dad51eba281f2325f4e083f01efcfe"))



if __name__=="__main__":
    root,table_root,package=map(Path,sys.argv[1:])
    audit_tables(table_root)
    configurations(root,table_root,package)
