"""Strict archive integrity and cross-platform reproduction comparison for HAL 17.1."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def strict_source(root):
    rows={}
    for line in (root/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        expected,name=line.split(maxsplit=1)
        name=name.strip().lstrip("*")
        if Path(name).name!=name or name in rows or sha(root/name)!=expected.lower():
            raise ValueError(f"Kaynak hash doğrulaması başarısız: {name}")
        rows[name]=expected.lower()
    manifest=json.loads((root/"integration_manifest.json").read_text(encoding="utf-8"))
    for task in manifest["tasks"]:
        for name,checksum in task["files"].items():
            if rows.get(name)!=checksum:
                raise ValueError(f"Üretici manifesti SHA uyuşmazlığı: {name}")
    for key,name in (("loader_sha256","load_model_data.py"),("dictionary_sha256","data_dictionary.md")):
        if rows.get(name)!=manifest[key]:
            raise ValueError(f"Manifest SHA uyuşmazlığı: {name}")
    return rows


def parquet_equal(a,b):
    x,y=pq.ParquetFile(a),pq.ParquetFile(b)
    if not x.schema_arrow.equals(y.schema_arrow) or x.metadata.num_rows!=y.metadata.num_rows:
        raise ValueError(f"Parquet şeması veya satır sayısı uyuşmuyor: {a.name}")
    largest=0.0
    for left,right in zip(x.iter_batches(batch_size=40000),y.iter_batches(batch_size=40000),strict=True):
        la,ra=left.to_pandas(),right.to_pandas()
        for name in la:
            old,new=la[name],ra[name]
            if pd.api.types.is_float_dtype(old):
                if not old.isna().equals(new.isna()):
                    raise ValueError(f"NaN maskesi uyuşmuyor: {a.name}/{name}")
                p,q=old.dropna().to_numpy(),new.dropna().to_numpy()
                np.testing.assert_allclose(p,q,rtol=1e-10,atol=1e-8,err_msg=f"{a.name}/{name}")
                if p.size:
                    largest=max(largest,float(np.max(np.abs(p-q))))
            elif not old.equals(new):
                raise ValueError(f"Kesin alan uyuşmuyor: {a.name}/{name}")
    return largest


def compare(root,reproduced):
    strict_source(root)
    core=list(pd.read_csv(root/"reproduction_compare.csv").file)
    result={}
    for name in core:
        if name=="integration_manifest.json":
            continue
        a,b=root/name,reproduced/name
        left,right=sha(a),sha(b)
        delta=0
        if left==right:
            reason="exact"
        elif name.endswith(".parquet"):
            delta=parquet_equal(a,b)
            reason="numeric_equivalent" if delta>0 else "parquet_encoding_equivalent"
        elif a.read_bytes().replace(b"\r\n",b"\n")==b.read_bytes().replace(b"\r\n",b"\n"):
            reason="line_endings"
        else:
            raise ValueError(f"İçerik eşleşmiyor: {name}")
        result[name]=dict(file=name,reason=reason,max_abs_diff=delta,original_sha256=left,reproduced_sha256=right)
    name="integration_manifest.json"
    left,right=json.loads((root/name).read_text()),json.loads((reproduced/name).read_text())
    for a,b in zip(left["tasks"],right["tasks"],strict=True):
        if a["files"].keys()!=b["files"].keys():
            raise ValueError("Yeniden üretim manifestinde dosya listesi değişti")
        for file in a["files"]:
            if a["files"][file]!=sha(root/file) or b["files"][file]!=sha(reproduced/file):
                raise ValueError(f"Manifest kendi dosyasıyla uyuşmuyor: {file}")
            if a["files"][file]!=b["files"][file] and file not in result:
                raise ValueError(f"Farklı hash içerik olarak denetlenmedi: {file}")
            b["files"][file]=a["files"][file]
    if left!=right:
        raise ValueError("Manifest hash dışındaki sözleşme alanları uyuşmuyor")
    a,b=sha(root/name),sha(reproduced/name)
    result[name]=dict(file=name,reason="exact" if a==b else "verified_manifest_references",max_abs_diff=0,
                      original_sha256=a,reproduced_sha256=b)
    return pd.DataFrame(result.values())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("source","reproduced","report"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    report=compare(args.source,args.reproduced)
    report.to_csv(args.report,index=False)
    print(report.reason.value_counts().to_dict(), "max", report.max_abs_diff.max(), "rows",len(report))
