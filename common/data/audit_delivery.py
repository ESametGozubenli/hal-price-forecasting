"""Read-only, pre-training audit for a delivered table and its proposed schema."""
import argparse
import json
from pathlib import Path

from common.data.contracts import check_source_hashes
from common.data.dataset import DatasetSchema,load_dataset
from common.splitting.temporal import Fold,split_fold,validate_windows
from common.training.artifacts import digest
from common.training.training_runner import _config


def audit_delivery(data_path, manifest):
    schema=DatasetSchema(**manifest["schema"])
    contract=manifest["data_contract"]
    if schema.resolution=="monthly" and contract.get("monthly_origin_policy")!=schema.monthly_origin_policy:
        raise ValueError("Aylık başlangıç ile H1 eşlemesi beyan edilmeli")
    source=_config("project_scope")["source"]["sha256"]
    check_source_hashes(contract["hal_source_sha256"],source)
    shared=contract["common_source_sha256"]
    counterpart=contract.get("counterpart_source_sha256")
    check_source_hashes(shared,shared if schema.task=="regression" and counterpart is None else counterpart)
    hashed=digest(data_path)
    if hashed.lower()!=manifest["dataset_sha256"].lower():
        raise ValueError("Teslim dosyası SHA-256 uyuşmazlığı")
    if not schema.observation_columns:
        raise ValueError("Teslim gözlem sütunları eşlenmeli")
    data=load_dataset(data_path,schema)
    if digest(data_path)!=hashed:
        raise ValueError("Veri okunurken değişti")
    validate_windows(data,schema)
    policy=_config(f"{schema.resolution}_config")
    dates=policy["date_policy"]
    checks=[]
    for item in [*dates["folds"],dates["validation"],dates["final_test"]]:
        fold=Fold(**item)
        if fold.name not in schema.membership_columns:
            raise ValueError(f"Teslim bölüm eşlemesi eksik: {fold.name}")
        train,evaluation,counts=split_fold(data,schema,fold,policy["tasks"][schema.task]["window_policy"],validated=True)
        checks.append(dict(fold=fold.name,train_rows=len(train),evaluation_rows=len(evaluation),**counts))
    return dict(rows=len(data),dataset_sha256=hashed,checks=checks)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("manifest",type=Path)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    print(json.dumps(audit_delivery(args.data,manifest),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
