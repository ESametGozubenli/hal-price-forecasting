"""Immutable source evidence and parsers for the audited IBB and TCMB feeds."""
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import math
import os
import uuid
import time
import unicodedata
import xml.etree.ElementTree as ET
import httpx
import pandas as pd

ZONE = ZoneInfo("Europe/Istanbul")
HAL_URL = "https://halfiyatlaripublicdata.ibb.gov.tr/api/HalManager/getProductPricebyDay"
TCMB_POLICY = "https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB%20TR/Main%20Menu/Temel%20Faaliyetler/Doviz%20Efektif/Doviz%20ve%20Efektif%20Piyasalari/Gosterge%20Niteligindeki%20Kurlar"
CATEGORIES = {5:"Meyve",6:"Sebze",7:"İthal Ürünler"}


def availability(day, evidence):
    """Earliest allowed local instant, retaining delay beyond nominal next midnight."""
    nominal = pd.Timestamp(day) + pd.Timedelta(days=1)
    if evidence is None:
        return nominal
    stamp = pd.Timestamp(evidence)
    if stamp.tzinfo is None:
        raise ValueError("Erişim kanıtı için saat dilimi zorunlu")
    return max(nominal, stamp.tz_convert(ZONE).tz_localize(None))


def parse_hal(data, day):
    obj = json.loads(data)
    rows = obj.get("Results")
    if obj.get("ResponseStatus") is not True or obj.get("ErrorGUID") is not None or not isinstance(rows,list):
        raise ValueError("HAL yanıt şeması")
    if not all(isinstance(r,dict) and str(r.get("GuneAit",""))[:10]==day for r in rows):
        raise ValueError("HAL yanlış kayıt tarihi")
    # No pagination contract was returned in the audited feed. Reject advertised incomplete pages.
    metadata = {k.casefold():v for k,v in obj.items()}
    if any(metadata.get(k) for k in ("hasnext","hasnextpage","nextpage","next","nextpagetoken")):
        return "PARTIAL_RESPONSE", []
    for key in ("totalcount","totalrecords","totalitems"):
        if metadata.get(key) is not None and int(metadata[key]) > len(rows):
            return "PARTIAL_RESPONSE", []
    return ("OBSERVED_DATA" if rows else "UNKNOWN_PUBLICATION"), rows


def parse_fx(data, day):
    xml = ET.fromstring(data)
    if pd.to_datetime(xml.attrib["Tarih"],format="%d.%m.%Y").date().isoformat()!=day:
        raise ValueError("TCMB yanlış bülten tarihi")
    if "Date" in xml.attrib and pd.to_datetime(xml.attrib["Date"],format="%m/%d/%Y").date().isoformat()!=day:
        raise ValueError("TCMB ikinci tarih uyuşmazlığı")
    result={}
    for key in ("USD","EUR"):
        values=xml.findall(f"./Currency[@CurrencyCode='{key}']")
        if len(values)!=1 or values[0].findtext("Unit")!="1":
            raise ValueError("TCMB döviz veya birim şeması")
        v=float(values[0].findtext("ForexSelling"))
        if not math.isfinite(v) or v<=0:
            raise ValueError("TCMB ForexSelling geçersiz")
        result[key.lower()+"_try"]=v
    return "OBSERVED_DATA",result


def collect(client, kind, day, raw_dir, config, *, clock=lambda:datetime.now(ZONE), sleeper=time.sleep):
    t=date.fromisoformat(day)
    if t>clock().date():
        raise ValueError("Gelecek tarih sorgulanamaz")
    url=HAL_URL if kind=="hal" else t.strftime("https://www.tcmb.gov.tr/kurlar/%Y%m/%d%m%Y.xml")
    result={"source":kind,"observation_date":day,"url":url,"http":None,"status":"FETCH_FAILED",
            "published_at":None,"first_seen_at":None,"available_at":None,"retrieved_at":None,
            "sha256":None,"raw_file":None,"rows":0,"retry_count":0}
    for attempt in range(config["retries"]+1):
        try:
            response=client.post(url,json={"item":{"Day":day}}) if kind=="hal" else client.get(url)
            result["http"]=response.status_code
            if result["http"] not in (408,429,500,502,503,504) or attempt==config["retries"]:
                break
        except httpx.TransportError as exc:
            result["error"]=type(exc).__name__
            response=None
        if attempt<config["retries"]:
            sleeper(config["backoff_seconds"]*2**attempt)
    result["retry_count"]=attempt
    result["retrieved_at"]=clock().isoformat()
    if response is None:
        return result
    data=response.content
    digest=sha256(data).hexdigest()
    file=raw_dir/kind/(digest+(".json" if kind=="hal" else ".xml"))
    file.parent.mkdir(parents=True,exist_ok=True)
    if not file.exists():
        tmp=file.with_name(file.name+"."+uuid.uuid4().hex+".tmp")
        try:
            with tmp.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp,file)
        finally:
            tmp.unlink(missing_ok=True)
    if sha256(file.read_bytes()).hexdigest()!=digest:
        raise ValueError("Ham kaynak SHA-256 uyuşmazlığı")
    result.update(sha256=digest,raw_file=f"{kind}/{file.name}")
    if result["http"]==404 and kind=="fx" and (t.weekday()>=5 or day in config["fx_verified_holidays"]):
        result.update(status="CONFIRMED_NO_PUBLICATION",proof=TCMB_POLICY)
    elif result["http"]==404 and kind=="fx":
        result["status"]="UNKNOWN_PUBLICATION"
    elif result["http"]==200:
        try:
            status,rows=(parse_hal if kind=="hal" else parse_fx)(data,day)
            result.update(status=status,rows=len(rows))
            if status=="OBSERVED_DATA":
                result["first_seen_at"]=result["retrieved_at"]
                result["available_at"]=availability(day,result["first_seen_at"]).isoformat()
        except (ValueError,TypeError,KeyError,AttributeError,ET.ParseError) as exc:
            result.update(status="PARTIAL_RESPONSE",error=type(exc).__name__)
    return result


def _name(value):
    return unicodedata.normalize("NFC"," ".join(str(value).split()))


def clean_hal(rows, catalog, evidence):
    candidates={}
    for p in catalog.itertuples():
        candidates.setdefault((p.product_id.lower(),p.category,_name(p.product_name)),[]).append(p)
    cleaned=[]
    rejected=[]
    for offset,r in enumerate(rows,1):
        category=CATEGORIES.get(r.get("KategoriId"))
        items=candidates.get((str(r.get("TabelaGId","")).strip().lower(),category,_name(r.get("UrunAd",""))),[])
        try:
            low,high=float(r["EnDusukFiyat"]),float(r["EnYuksekFiyat"])
        except (ValueError,TypeError,KeyError):
            low=high=float("nan")
        if r.get("HalTurId")!=2 or not category:
            reason="OUT_OF_SCOPE"
        elif r.get("BirimTurId")!=1:
            reason="NON_KG"
        elif not (math.isfinite(low) and math.isfinite(high) and 0<low<=high):
            reason="INVALID_PRICE"
        elif len(items)!=1:
            reason="UNMATCHED_OR_AMBIGUOUS"
        else:
            p=items[0]; mid=(low+high)/2
            cleaned.append({"date":pd.Timestamp(evidence["observation_date"]),"series_id":p.series_id,
                "product_id":p.product_id,"product_name":p.product_name,"category":p.category,"unit":p.unit,
                "min_price":low,"max_price":high,"mid_price":mid,"price_spread":high-low,"relative_price_spread":(high-low)/mid,
                "has_observation":True,"source_sha256":evidence["sha256"],"source_row":offset,
                "available_at":pd.Timestamp(evidence["available_at"])})
            continue
        rejected.append({"reason":reason,"source_row":offset,"source_sha256":evidence["sha256"],
                         "product_id":str(r.get("TabelaGId","")),"observation_date":evidence["observation_date"]})
    return cleaned,rejected
