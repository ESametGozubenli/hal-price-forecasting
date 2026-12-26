from datetime import date
from html import unescape
import json
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).parent / "external_fx_work"
MONTHS = "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()
ORIGIN = "https://www.borsaistanbul.com/resmi-tatil-gunleri"
PATTERN = r"(\d[\d\-–, ]*)\s+(" + "|".join(MONTHS) + r")\b"


def text(value):
    return " ".join(unescape(re.sub("<[^>]*>", " ", value)).split())


def calendar(document):
    days = {}
    for match in re.findall(r"<tr\b[^>]*>(.*?)</tr>", document, re.S):
        cells = [text(v) for v in re.findall(r"<td\b[^>]*>(.*?)</td>", match, re.S)]
        if len(cells) != 3:
            continue
        table_date, holiday, status = cells
        year = re.search(r"\b20\d{2}\b", table_date)
        if not year:
            continue
        for numbers, month in re.findall(PATTERN, table_date[:year.start()]):
            values = list(map(int, re.findall(r"\d+", numbers)))
            if len(values) == 2 and ("-" in numbers or "–" in numbers):
                values = list(range(values[0], values[-1]+1))
            for day in values:
                when = date(int(year.group()), MONTHS.index(month)+1, day).isoformat()
                days[when] = (holiday, "kapalı" if status == "Kapalı" else "yarım gün")
    return days


def main():
    days = calendar((ROOT / "bist_tatil.html").read_text(encoding="utf-8"))
    probed = pd.read_csv(ROOT / "tcmb_bulten_karsilastirma.csv")
    gaps = probed.loc[probed.local_gap].copy()
    gaps["takvim_olayi"] = [days.get(d, ("", ""))[0] for d in gaps.date]
    gaps["takvim_durumu"] = ["sağ sınır" if boundary else days.get(d, ("", "takvimde yok"))[1]
                            for d, boundary in zip(gaps.date, gaps.boundary_unseen)]
    gaps["takvim_kaynağı"] = ORIGIN
    target = ROOT / "reports"
    target.mkdir(exist_ok=True)
    gaps[["date", "status", "takvim_olayi", "takvim_durumu", "takvim_kaynağı", "url"]].to_csv(
        target / "kur_bosluklari_tatil_denetimi.csv", index=False, encoding="utf-8-sig")
    print(gaps.takvim_durumu.value_counts().to_string())
    print(gaps.loc[gaps.takvim_durumu.eq("takvimde yok"),["date","status"]].to_string(index=False))
    (target/"takvim_kontrolu.json").write_text(json.dumps(gaps.takvim_durumu.value_counts().to_dict(),
                                                         ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
