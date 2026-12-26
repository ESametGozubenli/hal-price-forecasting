from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd
import requests

P = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "external_fx_work"
SOURCE = P / "data/regression/burak_17_1/source"
CUR = {"USD": "usd_try", "EUR": "eur_try"}
SAMPLE = ["2015-12-31", "2016-01-04", "2016-01-15", "2016-12-16", "2017-01-03",
          "2018-08-10", "2018-08-13", "2018-08-17", "2018-08-27", "2019-12-31",
          "2020-03-11", "2020-11-06", "2021-07-16", "2021-07-26", "2021-12-17",
          "2021-12-20", "2021-12-21", "2022-06-10", "2022-12-30", "2023-06-07",
          "2023-06-08", "2023-12-29", "2024-04-09", "2024-04-15", "2024-12-31",
          "2025-03-19", "2025-10-24", "2025-10-27", "2025-12-31", "2026-01-02",
          "2026-03-19", "2026-06-12", "2026-08-14", "2026-09-25", "2026-10-01",
          "2026-10-22", "2026-10-23", "2026-10-26"]


def get(day):
    url = f"https://www.tcmb.gov.tr/kurlar/{day:%Y%m}/{day:%d%m%Y}.xml"
    path = OUT / "bulletins" / f"{day:%Y-%m-%d}.xml"
    record = {"date": day.date().isoformat(), "url": url}
    try:
        if path.is_file():
            content = path.read_bytes()
        else:
            if "--offline" in sys.argv:
                statuses = OUT / "http_status" / f"{day:%Y-%m-%d}.txt"
                return record | {"status": statuses.read_text(encoding="utf-8-sig").strip() if statuses.exists() else "not_fetched"}
            response = requests.get(url, timeout=(7, 12), headers={"User-Agent": "HAL-EFX-research/1.0"})
            if response.status_code != 200:
                return record | {"status": f"HTTP {response.status_code}"}
            content = response.content
        page = ET.fromstring(content)
        if page.tag != "Tarih_Date" or datetime.strptime(page.attrib["Tarih"], "%d.%m.%Y").date() != day.date():
            return record | {"status": "wrong_xml_or_date"}
        record["bulletin"] = page.attrib.get("Bulten_No", "")
        for cur in CUR:
            entry = next(x for x in page.findall("Currency") if x.attrib.get("CurrencyCode") == cur)
            assert entry.findtext("Unit") == "1"
            for col, node in (("selling", "ForexSelling"), ("banknote", "BanknoteSelling"), ("buying", "ForexBuying")):
                value = entry.findtext(node).strip()
                record[f"{cur}_{col}"] = str(Decimal(value.replace(",", ".")))
        if not path.exists():
            path.write_bytes(content)
        return record | {"status": "verified_xml", "xml_sha256": sha256(content).hexdigest()}
    except (requests.RequestException, ValueError, KeyError, ET.ParseError, StopIteration, AssertionError, AttributeError) as exc:
        return record | {"status": "error", "error": str(exc)}


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "bulletins").mkdir(exist_ok=True)
    stamp = OUT / "started_utc.txt"
    if not stamp.exists():
        stamp.write_text(datetime.now(timezone.utc).isoformat())
    local = pd.read_parquet(SOURCE / "external_daily.parquet", columns=["reference_date", "fx_observation_date",
                                                                        "fx_available_date", "usd_try", "eur_try"])
    local["source"] = pd.to_datetime(local.fx_observation_date)
    local["availability"] = pd.to_datetime(local.fx_available_date)
    assert local.reference_date.is_unique and local.reference_date.sort_values().diff().dropna().dt.days.eq(1).all()
    assert (local.availability - local.source).dt.days.eq(1).all() and local.availability.le(local.reference_date).all()
    assert local.groupby("source")[list(CUR.values())].nunique().eq(1).all().all()
    known = local.drop_duplicates("source").set_index("source").sort_index()
    weekdays = pd.date_range(local.reference_date.min(), local.reference_date.max(), freq="B")
    gaps = weekdays.difference(known.index)
    sample = pd.DatetimeIndex(SAMPLE)
    days = sample.union(gaps)
    (OUT / "requested_dates.txt").write_text("\n".join(d.strftime("%Y-%m-%d") for d in days) + "\n")
    if "--list" in sys.argv:
        return
    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, row in enumerate(pool.map(get, days), 1):
            day = pd.Timestamp(row["date"])
            row.update(sample=day in sample, local_gap=day in gaps,
                       boundary_unseen=day + pd.Timedelta(days=1) > local.reference_date.max())
            if day in known.index:
                for currency, field in CUR.items():
                    amount = known.at[day, field]
                    row[f"{currency}_local"] = amount
                    if row["status"] == "verified_xml":
                        row[f"{currency}_matches"] = abs(Decimal(str(amount)) - Decimal(row[f"{currency}_selling"])) < Decimal("0.00000001")
                        row[f"{currency}_matches_banknote"] = abs(Decimal(str(amount)) - Decimal(row[f"{currency}_banknote"])) < Decimal("0.00000001")
            results.append(row)
            if index % 20 == 0 or index == len(days):
                print(f"{index}/{len(days)} TCMB tarih sorgusu tamamlandı.", flush=True)
                pd.DataFrame(results).to_csv(OUT / "tcmb_bulten_karsilastirma.csv", index=False, encoding="utf-8-sig")
    proof = {}
    for factor in CUR:
        compared = [row for row in results if f"{factor}_matches" in row]
        proof[factor] = {"compared": len(compared), "matches": sum(row[f"{factor}_matches"] for row in compared),
                         "first": min((row["date"] for row in compared), default=None),
                         "last": max((row["date"] for row in compared), default=None)}
    frame = pd.DataFrame(results)
    proof["gaps"] = frame.loc[frame.local_gap & ~frame.boundary_unseen, "status"].value_counts().to_dict()
    proof["boundary"] = frame.loc[frame.local_gap & frame.boundary_unseen, "date"].tolist()
    print(json.dumps(proof, ensure_ascii=False), flush=True)
    (OUT / "source_check.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
