"""Extend inference with locally verified daily TCMB observations."""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

DAY=pd.Timedelta(hours=24)
RATES=("usd_try","eur_try")
ROOT=Path(__file__).resolve().parents[2]


@lru_cache(maxsize=4)
def observations(root):
    root=Path(root)
    evidence=root/"reports/external_fx"
    daily=root/"data/regression/burak_17_1/source/external_daily.parquet"
    raw=pd.read_parquet(daily,columns=["fx_observation_date",*RATES]).drop_duplicates()
    raw["fx_observation_date"]=pd.to_datetime(raw.fx_observation_date)
    rows=raw.set_index("fx_observation_date",verify_integrity=True)
    proof=pd.read_csv(evidence/"tcmb_bulten_karsilastirma.csv").set_index("date",verify_integrity=True)
    extension=[]
    last=rows.index.max()
    for p in sorted((evidence/"tcmb_bultenleri").glob("*.xml")):
        d=pd.Timestamp(p.stem)
        if d<=last:
            continue
        data=p.read_bytes()
        if p.stem not in proof.index or proof.loc[p.stem,"status"]!="verified_xml" or proof.loc[p.stem,"xml_sha256"]!=sha256(data).hexdigest():
            continue
        xml=ET.fromstring(data)
        if pd.to_datetime(xml.attrib["Tarih"],format="%d.%m.%Y")!=d:
            raise ValueError("TCMB bülten tarihi uyuşmuyor")
        values={}
        for col in RATES:
            item=xml.find(f"./Currency[@CurrencyCode='{col[:3].upper()}']")
            if item.findtext("Unit")!="1":
                raise ValueError("TCMB birim uyuşmazlığı")
            values[col]=float(item.findtext("ForexSelling"))
        if not all(np.isfinite(v) and v>0 for v in values.values()):
            raise ValueError("TCMB satış değeri geçersiz")
        extension.append({"fx_observation_date":d,**values})
    if extension:
        rows=pd.concat([rows,pd.DataFrame(extension).set_index("fx_observation_date",verify_integrity=True)])
    return rows.sort_index()


def daily_fx(origin,root=ROOT):
    data=observations(Path(root))
    origin=pd.Timestamp(origin)
    # Historical observed coverage plus explicitly verified local bulletins.
    # Do not project an unverified source tail beyond the latest release.
    if origin>data.index.max()+DAY or origin-8*DAY<data.index.min():
        return None
    def asof(at):
        known=data.loc[:at-DAY]
        return known.iloc[-1]
    current, prior=asof(origin),asof(origin-7*DAY)
    out={"fx_observation_date":current.name,"fx_available_date":current.name+DAY}
    for name in RATES:
        stem=name[:3]
        out[name]=current[name]
        out[f"{stem}_change_7d_pct"]=100*(current[name]/prior[name]-1)
        out[f"{stem}_data_age_days"]=(origin-current.name).days
    return out

