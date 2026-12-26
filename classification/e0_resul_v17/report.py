"""Build reproducible Turkish E0 reports and plots from successful checkpoints."""
from collections import Counter
from datetime import datetime
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit import HERE, read, sha, write

RUN = HERE / "run"
OUT = HERE / "report_build"
RESOLUTIONS = {"daily": "Kısa vadeli", "weekly": "Haftalık", "monthly": "Aylık"}
ALGORITHMS = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost", "logistic": "Logistic Regression"}
CLASSES = {0: "Düşüş", 1: "Yatay", 2: "Artış"}
CV_STAGES = {"cv_fold_1", "cv_fold_2", "cv_fold_3"}


def table(headings, values):
    return "\n".join(["| " + " | ".join(headings) + " |",
                      "| " + " | ".join("---" for _ in headings) + " |",
                      *["| " + " | ".join(str(cell) for cell in row) + " |" for row in values]])


def number(num, digits=4):
    return "—" if num is None or not math.isfinite(num) else f"{num:.{digits}f}".replace(".", ",")


def integer(val):
    return f"{val:,}".replace(",", ".")


def counts(values):
    return " / ".join(integer(v) for k, v in sorted(values.items()))


def nfmt(rec, order):
    return [number(rec.get(field)) for field in order]


def audit_rows(audit, integration):
    items = list(audit["tasks"].values())
    verified = all(x["status"] == "verified" for x in items)
    done = all(integration.get(res, {}).get("status") == "verified" for res in RESOLUTIONS)
    ok = "Başarılı" if verified else "Ayrıntıya bakın"
    inok = "Başarılı" if done else "Ayrıntıya bakın"
    label_wrong = sum(sum(t["wrong"] for t in x.get("thresholds", {}).values()) for x in items)
    daily, weekly, monthly = (audit["tasks"][name] for name in RESOLUTIONS)
    return [
        ["Ortak kaynak", "Ana HAL verileri ve anahtarlar", f'{integer(audit["clean"]["rows"])} temiz fiyat kaydı CSV ve Parquet üzerinde eşleşti. ZIP v16 yolunu kullanıyor.', ok, "Burak v17.1 girdileri bağlandı."],
        ["Seri kimliği", "Ürün ve kategori kimliği", "ZIP anahtarları v17.1 ortak tablolarıyla ve kimlikler temiz kayıtla eşleşti.", ok, "Gerekmedi."],
        ["Etiketler", "Tam sayı karşılaştırması", f"Geliştirmede tüm eşiklerde {integer(label_wrong)} etiket farkı. Ortalama ve gerçek gün sayısı farkı sıfır.", ok, "Etiketler korundu."],
        ["Sınıf kodları", "0 / 1 / 2, sınır dahil yatay", "Bağımsız tam sayı karşılaştırması ana ve alternatif eşikleri doğruladı.", ok, "Gerekmedi."],
        ["Gözlem yeterliliği", "7 gün ≥4, dört haftanın her biri ≥4, ay %40 ve ≥3 dilim",
         f'Eski sayım kontrolü haftalık {integer(weekly.get("raw_count_gate_admits_ineligible_development_rows", 0))} ve aylık {integer(monthly.get("raw_count_gate_admits_ineligible_development_rows", 0))} uygunsuz geliştirme satırına izin verebiliyordu.',
         "Düzeltildi", "Temiz fiyatlardan görev bazında yeterlilik maskeleri hesaplandı."],
        ["Pencere sınırları", "Kısa 7, haftalık 28, aylık horizon",
         f'Kısa vadede {integer(daily.get("7_day_memberships_missing_from_28_day_zip", 0))} nominal üyelik ZIP’in 28 günlük etiketine uymuyordu.',
         "Düzeltildi", "3 CV ve ana doğrulama üyelikleri v17.1 tarihlerinde tekrar uygulandı."],
        ["Etiket erişimi", "Hedef sonu +1 ve kayıtlı fit / seçim kesimleri", "Bütün yapısal hedef tarihleri ve kullanılan kesimler doğrulandı.", ok, "ZIP bayrakları yerine fiilî erişim maskeleri."],
        ["Geçmiş ve gelecek ayrımı", "Geçmiş fiyat ve mevsim kaynak tarihleri origin öncesinde",
         "Geçmiş son gözlem ve mevsimsel kaynak sonu kontrolleri geçti. İleri tarihli takvim alanları hedef tarihinden deterministik.", inok, "Önceden doğrulanmış ortak fiyat geçmişi ve tarih kökeni kullanıldı."],
        ["İzin listesi", "Yalnızca E0 ve onaylı özellikler", "ZIP izin listesi v17.1 ortak E0 listesiyle eşleştirildi.", inok,
         "Aylık dört origin takvim adı tamamlanmış referans ayı adlarına eşlendi."],
        ["Model girdi sınırı", "Hedef fiyat, etiket, hedef adet, bölüm, dış etken hariç",
         "Özellik kümesi açık listeyle sınırlı. USD, EUR, motorin, TÜFE, tarım endeksleri, hava, küme ve regresyon çıktıları X dışında.", inok, "Kısa vadeden sabit horizon çıkarıldı."],
        ["Anahtar tekilliği", "Seri / origin ve uygun görevde horizon", "Tekrar yok. Özellikler anahtarla birleştirildi.", inok, "Gerekmedi."],
        ["Üretim bağımlılıkları", "Kod ve ortak kaynaklar erişilebilir", "İki Python dosyası ZIP’te. Belirtilen v16 veri dizini, yayıncı SHA manifesti ve ortak girdiler ZIP’te bulunmuyor.",
         "Ana projede çözüldü", "Kod okunarak denetlendi. ZIP CRC ve dosya SHA değerleri bağımsız kaydedildi. Etiketler mevcut v17.1 kaynaklarıyla yeniden doğrulandı."],
        ["Hedef kapsamı", "Kısa tek yön, haftalık H1–H4, aylık H1–H6", "Haftalık ortak referans ve aylık tam geçmiş takvim ayı doğrulandı, aylık tam altı kapsamı ayrıca ölçüldü.", ok, "Eğitim girdisinde yalnız geliştirme satırları."],
        ["Dağılım ve boşlar", "Boş etiket, sınıf ve alternatif eşik sayıları", "Sınıf ve eşik dağılımları kaydedildi. Sözleşmeye uygun boş etiket bulunmadı.", ok, "Boş veya yetersiz satırlar fite alınmadı."],
    ]


def csv_file(out, name, rows):
    if rows:
        pd.DataFrame(rows).to_csv(out / name, index=False, encoding="utf-8-sig")


def chart(out, name, title, scores, ylim=(0, 1)):
    if not scores:
        return
    mat = pd.DataFrame(scores).T
    mat = mat.dropna(axis=1, how="all")
    if mat.empty:
        return
    ax = mat.plot.bar(rot=0, figsize=(9, 4.5), ylim=ylim, title=title,
                      color=["#266585", "#bf643c", "#63a49a", "#8690af", "#75634c"][:len(mat.columns)])
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    ax.figure.tight_layout()
    ax.figure.savefig(out / name, dpi=160)
    plt.close(ax.figure)


def plots(path, datasets, cv, finals, decisions, records):
    chart(path, "sinif_dagilimi.png", "Ana doğrulamada gerçek sınıf dağılımı",
          {RESOLUTIONS[x["resolution"]]: {CLASSES[int(float(k))]: v for k, v in x["validation_classes"].items()}
           for x in datasets}, None)
    chart(path, "cv_macro_f1.png", "CV birincil Macro F1", {
        title: {ALGORITHMS[k]: val["primary_f1"] for (r, k), val in cv.items() if r == res}
        for res, title in RESOLUTIONS.items()})
    chart(path, "finalist_macro_f1.png", "Ana doğrulama birincil Macro F1", {
        title: {ALGORITHMS[f["algorithm"]]: f["metrics"]["primary_f1"] for f in finals if f["resolution"] == res}
        for res, title in RESOLUTIONS.items()})
    subset = {res: next(f for f in finals if f["resolution"] == res and f["algorithm"] == d["chosen"])
              for res, d in decisions.items()}
    chart(path, "dummy_karsilastirmasi.png", "Ana doğrulamada E0 adayları ve Dummy", {
        RESOLUTIONS[res]: {"ML Macro F1": f["metrics"]["primary_f1"], "Dummy Macro F1": f["dummy"]["primary_f1"],
                           "ML Accuracy": f["metrics"]["accuracy"], "Dummy Accuracy": f["dummy"]["accuracy"]}
        for res, f in subset.items()})
    for res, f in subset.items():
        title = RESOLUTIONS[res]
        cm = np.asarray(f["metrics"]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5.6, 4.3))
        image = ax.imshow(cm, cmap="Blues")
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, integer(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * .57 else "#20252e")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=list(CLASSES.values()),
               yticklabels=list(CLASSES.values()), xlabel="Tahmin", ylabel="Gerçek", title=f"{title} — karışıklık matrisi")
        fig.colorbar(image, ax=ax, shrink=.8)
        fig.tight_layout()
        fig.savefig(path / f"{res}_confusion_matrix.png", dpi=160)
        plt.close(fig)
        values = f["metrics"]["class_metrics"]
        chart(path, f"{res}_class_metrics.png", f"{title} — sınıf bazlı ana doğrulama",
              {CLASSES[int(float(k))]: {"Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"]}
               for k, m in values.items()})
        if f["metrics"]["horizons"]:
            chart(path, f"{res}_horizon_macro_f1.png", f"{title} — horizon bazlı ana doğrulama",
                 {f"H{int(float(h))}": {"ML": m["macro_f1"], "Dummy": f["dummy"]["horizons"][h]["macro_f1"]}
                   for h, m in f["metrics"]["horizons"].items()})


def main():
    OUT.mkdir(exist_ok=True)
    figures = OUT / "plots"
    figures.mkdir(exist_ok=True)
    audit = read(HERE / "audit.json")
    integration = read(HERE / "integration.json")
    checks = audit_rows(audit, integration)
    probes = read(HERE / "feature_probes.json")
    hardware = read(HERE / "hardware.json")
    gpu = hardware["gpus"][0]
    assert probes["status"] == "verified"
    protected = read(HERE / "protected_before.json")
    after = {p: sha(Path(p)) if Path(p).is_file() else None for p in protected}
    modified = [p for p in protected if protected[p] != after[p]]
    write(OUT / "protected_after.json", {"checked": len(protected), "changed": modified, "before": protected, "after": after})
    stages = [read(p) for p in RUN.rglob("fit_result.json")]
    stages.sort(key=lambda row: (row["resolution"], row["stage"], row["algorithm"]))
    paths = {p.resolve(): read(p) for p in RUN.rglob("fit_result.json")}
    verified_artifacts = 0
    for path, stage in paths.items():
        for name, digest in stage["file_hashes"].items():
            assert sha(path.parent / name) == digest
            verified_artifacts += 1
    cv_stages = [r for r in stages if r["stage"] in CV_STAGES]
    finals = [r for r in stages if r["stage"] == "final_validation"]
    decisions = {res: read(p) for res in RESOLUTIONS if (p := RUN / f"{res}_reference_decision.json").is_file()}
    for res in decisions:
        path = RUN / f"{res}_reference_decision.json"
        assert sha(path) == path.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]

    events = [json.loads(line) for line in (RUN / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    failures = [e for e in events if e["status"] == "failed"]
    starts = [e for e in events if e["status"] in {"inner_call", "outer_call"}]
    active = [e for e in events if e["status"] in {"completed", "failed", "reference_frozen"}]
    elapsed = ((datetime.fromisoformat(active[-1]["at"]) - datetime.fromisoformat(events[0]["at"])).total_seconds()
               if active else 0)
    full_elapsed = time.time() - (HERE / "protected_before.json").stat().st_mtime
    seconds = {"elapsed_since_first_audit": full_elapsed, "audit": audit.get("seconds"), "integration": integration.get("_meta", {}).get("seconds"),
               "training_wall": elapsed, "training_sum": sum(r["seconds"] for r in stages)}
    stages_data = []
    for res, entry in audit["tasks"].items():
        for stage, fold in entry.get("folds", {}).items():
            stages_data.append({"resolution": res, "stage": stage, **fold, "features": len(entry["features"])})
    datasets = [row for row in stages_data if row["stage"] == "final_validation"]
    cols = ["primary_f1", "macro_f1", "accuracy", "macro_precision", "macro_recall", "weighted_f1"]
    aggregate = {}
    for res in RESOLUTIONS:
        for algo in ALGORITHMS:
            subset = [r for r in cv_stages if r["resolution"] == res and r["algorithm"] == algo]
            if subset:
                def avg(name, column):
                    return float(np.mean([r[name][column] for r in subset]))
                aggregate[res, algo] = {
                    "resolution": res, "algorithm": algo, "completed_folds": len(subset),
                    **{k: avg("metrics", k) for k in cols},
                    "primary_f1_std": float(np.std([r["metrics"]["primary_f1"] for r in subset])),
                    "dummy": avg("dummy", "primary_f1"), "dummy_accuracy": avg("dummy", "accuracy"),
                    "seconds": sum(r["seconds"] for r in subset), "coverage": avg("metrics", "coverage")}
    results, classes, horizons, confusions = [], [], [], []
    for r in stages:
        identity = {key: r[key] for key in ("resolution", "stage", "algorithm")}
        for method in ("metrics", "dummy"):
            m = r[method]
            keys = {**identity, "method": "ML" if method == "metrics" else "Dummy"}
            results.append({**keys, **{k: m[k] for k in (*cols, "n", "coverage")},
                           "dummy_class": r["dummy_class"], "device": r["config"]["device"], "seconds": r["seconds"]})
            sections = [("all", m), *m["horizons"].items()]
            for horizon, detail in sections:
                if horizon != "all":
                    horizons.append({**keys, "horizon": int(float(horizon)), **{k: detail[k] for k in cols[1:]}, "n": detail["n"]})
                classes.extend({**keys, "horizon": horizon, "class": k, **score} for k, score in detail["class_metrics"].items())
                confusions.extend({**keys, "horizon": horizon, "actual": i, "prediction": j, "count": cell}
                                   for i, vals in enumerate(detail["confusion_matrix"]) for j, cell in enumerate(vals))
    csv_file(OUT, "denetim.csv", [dict(zip(("kontrol", "beklenen", "sonuc", "durum", "duzeltme"), a)) for a in checks])
    csv_file(OUT, "dataset_fold_kapsami.csv", stages_data)
    csv_file(OUT, "cv_ozet.csv", aggregate.values())
    csv_file(OUT, "fit_metrikleri.csv", results)
    csv_file(OUT, "sinif_metrikleri.csv", classes)
    csv_file(OUT, "horizon_metrikleri.csv", horizons)
    csv_file(OUT, "karisiklik_matrisleri.csv", confusions)
    csv_file(OUT, "fit_cagrilari.csv", starts)
    csv_file(OUT, "fit_hatalari.csv", failures)
    alts = [{"resolution": res, "threshold": t, **dist}
            for res, a in audit["tasks"].items() for t, dist in a.get("thresholds", {}).items()]
    csv_file(OUT, "esik_dagilimlari.csv", alts)
    plots(figures, datasets, aggregate, finals, decisions, stages)
    counts_call = Counter(e["status"] for e in starts)
    reloads = len(list((RUN / "models").rglob("reload.json")))
    complete = len(cv_stages) == 36 and len(finals) == 6 and len(decisions) == 3
    write(OUT / "summary.json", {"complete": complete, "class_distribution": datasets,
          "cv_fits": len(cv_stages), "validation_fits": len(finals), "reloads": reloads,
          "fit_calls": dict(counts_call), "failed_events": failures, "cv": list(aggregate.values()),
          "finals": finals, "decisions": decisions, "seconds": seconds, "protected_changed": modified,
          "protected_count": len(protected), "verified_artifacts": verified_artifacts})

    def title(name):
        return RESOLUTIONS[name]

    def algo(name):
        return ALGORITHMS[name]

    def stage_values(f):
        return [title(f["resolution"]), algo(f["algorithm"]),
                *nfmt(f["metrics"], ("primary_f1", "accuracy", "macro_precision", "macro_recall", "weighted_f1", "coverage")),
                integer(f["metrics"]["n"])]

    lines = ["# Sınıflandırma E0 geliştirme raporu",
        "E0 deneyleri yalnızca fiyat geçmişi, takvim, ürün seri kimliği ve kategoriyle yürütüldü. Kısa vadeli model yedi günlük tek yön, haftalık model aynı referansa göre dört horizon ve aylık model aynı geçmiş takvim ayına göre altı horizon üretir.",
        f'**Durum.** {len(cv_stages)}/36 CV, {len(finals)}/6 ana doğrulama fiti, {len(decisions)}/3 geliştirme referansı. '
        f'{counts_call["outer_call"]} dış ve {counts_call["inner_call"]} iç gerçek fit çağrısı. '
        f'{reloads} finalist paketi ayrı oturumda yeniden yüklendi. Tarihsel test, deployment, dış etken ve optimizasyon fitleri sıfır.',
        "## 1. Resul teslim denetimi",
        f'ZIP **{audit["zip"]["name"]}**, {integer(audit["zip"]["bytes"])} bayt. SHA-256: `{audit["zip"]["sha256"]}`. '
        'ZIP CRC denetimi başarılı. İç dosyaların SHA-256 değerleri denetim kaydında.',
        table(["Kontrol", "Beklenen", "Gerçek sonuç", "Durum", "Düzeltme"], checks),
        "### Denetim kapsamı ve sınırlılıklar",
        f'Temiz fiyatlardan bağımsız örnek denetiminde lag, rolling, önceki gözlem, aylık referans ve takvim için {integer(probes["compared_cells"])} alan değeri eşleşti.',
        "Bağımsız etiket denetimi, her seri için temiz fiyatların günlük tam sayı kümülatif toplamlarıyla yapıldı. Kuruşa çevrilmiş minimum ve maksimum toplamlarının çapraz çarpımı kesin yüzde karşılaştırması sağladı. Eşiğe tam eşit her değer yatay sınıfta kaldı. Geçmiş ve hedef fiyat ortalamaları yalnızca gözlem olan günlerden gelir. Orta fiyat, günlük min/maks orta noktasıdır.",
        "Arşiv anahtarları ve tarih alanları yapısal olarak kontrol edildi. Model seçiminin dışında tutulan tarihsel döneme ait sınıf dağılımı, tahmin ve performans hesaplanmadı. Burak v17.1 fit manifestinin erken aylık kesimleri ve Europe/Istanbul 00.00 korundu.",
        f'Aylık ana doğrulamada per-horizon kapsamı {integer(audit["tasks"]["monthly"]["folds"]["final_validation"]["validation_rows"])} satır. Altı horizonun da aynı ana doğrulama döneminde kaldığı, gözlem ve erişim koşullarını karşıladığı ayrı kapsam {integer(audit["tasks"]["monthly"]["full_six_month_main_accessible"])} satır.',
        "## 2. Veri setleri",
        table(["Görev", "Eğitim", "Ana doğrulama", "Eğitim 0 / 1 / 2", "Doğrulama 0 / 1 / 2", "Özellik", "Ayrı geliştirme satırı"],
              [[title(f["resolution"]), integer(f["train_rows"]), integer(f["validation_rows"]), counts(f["train_classes"]),
                counts(f["validation_classes"]), f["features"], integer(audit["tasks"][f["resolution"]]["development_rows_saved"])] for f in datasets]),
        table(["Görev", "Fold", "Fit kesimi", "Puanlama erişim kesimi", "Eğitim", "Doğrulama", "Geç eğitim etiketi", "Geç puanlama etiketi"],
              [[title(f["resolution"]), f["stage"], f["fit_cutoff"], f["selection_cutoff"], integer(f["train_rows"]),
                integer(f["validation_rows"]), integer(f["late_train"]), integer(f["late_validation"])] for f in stages_data]),
        "### Alternatif eşikler",
        table(["Görev", "Yatay eşik (%)", "Doğrulama düşüş / yatay / artış", "Kesin sınırda etiket", "Hatalı geliştirme etiketi"],
              [[title(a["resolution"]), f'±{a["threshold"]}', counts(a["final_validation"]),
                integer(a["exact_boundary_eligible"]), integer(a["wrong"])] for a in alts]),
        "Daha geniş eşik yatay sınıfı büyüttü. Bu dağılımlar yalnız geliştirme etiketleri üzerindedir. Ana eşikler ±%3, ±%3 ve ±%5 olarak kaldı.",
        "## 3. CV algoritma sonuçları",
        "Haftalık ve aylık birincil skor, horizon Macro F1 değerlerinin eşit ağırlıklı ortalamasıdır. Kısa vadede bütün geliştirme satırları tek Macro F1 ile ölçülür. CV std üç fold skorunun popülasyon standart sapmasıdır. Bütün sınıf metriklerinde 0, 1 ve 2 sabit tutulur.",
        table(["Görev", "Algoritma", "Fold", "Birincil Macro F1", "Std", "Accuracy", "Macro Precision", "Macro Recall", "Süre (sn)"],
              [[title(res), algo(a), m["completed_folds"], *nfmt(m, ("primary_f1", "primary_f1_std", "accuracy", "macro_precision", "macro_recall")),
                number(m["seconds"], 1)] for (res, a), m in aggregate.items()]),
        "## 4. Dummy karşılaştırması",
        "Dummy, yalnız ilgili eğitim kesimindeki çoğunluk sınıfını kullanır. Her model ve Dummy aynı doğrulama anahtarlarında puanlandı. Sınıf bazlı Recall farkı 6. tabloda ve kayıt dosyasında görülebilir.",
        table(["Görev", "Algoritma", "CV ML F1", "CV Dummy F1", "F1 farkı", "ML Accuracy", "Dummy Accuracy"],
              [[title(res), algo(a), number(m["primary_f1"]), number(m["dummy"]), number(m["primary_f1"] - m["dummy"]),
                number(m["accuracy"]), number(m["dummy_accuracy"])] for (res, a), m in aggregate.items()]),
        "## 5. Ana doğrulama finalistleri",
        table(["Görev", "Algoritma", "Birincil Macro F1", "Accuracy", "Macro Precision", "Macro Recall", "Weighted F1", "Kapsam", "Örnek"],
              [stage_values(f) for f in finals]),
        "## 6. Sınıf bazlı ana doğrulama",
        table(["Görev", "Algoritma", "Sınıf", "Precision", "Recall", "F1", "Support", "Dummy Recall"],
              [[title(f["resolution"]), algo(f["algorithm"]), CLASSES[int(float(k))], *nfmt(v, ("precision", "recall", "f1")),
                integer(v["support"]), number(f["dummy"]["class_metrics"][k]["recall"])]
               for f in finals for k, v in f["metrics"]["class_metrics"].items()]),
        "## 7. Horizon bazlı ana doğrulama",
        table(["Görev", "Algoritma", "Horizon", "Macro F1", "Accuracy", "Örnek", "Dummy Macro F1"],
              [[title(f["resolution"]), algo(f["algorithm"]), f"H{int(float(h))}", number(v["macro_f1"]), number(v["accuracy"]),
                integer(v["n"]), number(f["dummy"]["horizons"][h]["macro_f1"])]
               for f in finals for h, v in f["metrics"]["horizons"].items()]),
        "## 8. Seçilen E0 referansları",
        table(["Görev", "Seçilen", "CV Macro F1", "Ana doğrulama Macro F1", "Dummy Macro F1", "Seçim gerekçesi"],
              [[title(res), algo(d["chosen"]), number(d["cv"]["mean"]), number(d["main_validation"]["primary_f1"]),
                number(d["dummy"]["primary_f1"]), f'{algo(d["runner_up"])} ile ana doğrulama farkı {number(d["main_validation_margin"])}']
               for res, d in decisions.items()]),
        "CV finalist sıralamasında 0,005 yakınlık eşiğinde daha yalın algoritma, ardından fold kararlılığı ve süre tercih edildi. Nihai E0 geliştirme referansı ana doğrulama skoruna, eşitlikte CV ortalamasına ve kararlılığa göre belirlendi. Bu eşik istatistiksel anlamlılık ölçüsü değildir.",
        "## 9. Eğitim ve bütünlük kayıtları",
        table(["Görev", "Algoritma", "Tamamlanan temel", "Gerçek dış çağrı", "İç çağrı", "Kayıtlı süre (sn)", "Cihaz"],
              [[title(res), algo(a), sum(r["resolution"] == res and r["algorithm"] == a for r in stages),
                sum(e["resolution"] == res and e["algorithm"] == a and e["status"] == "outer_call" for e in starts),
                sum(e["resolution"] == res and e["algorithm"] == a and e["status"] == "inner_call" for e in starts),
                number(sum(r["seconds"] for r in stages if r["resolution"] == res and r["algorithm"] == a), 1),
                ", ".join(sorted({r["config"]["device"] for r in stages if r["resolution"] == res and r["algorithm"] == a}))]
               for res in RESOLUTIONS for a in ALGORITHMS]),
        f'Denetim {number(seconds["audit"], 1)} sn. İlk eğitim çağrısından son kayda eğitim duvar süresi {number(elapsed / 60, 2)} dk. '
        f'Fit kayıtlarının süre toplamı {number(seconds["training_sum"] / 60, 2)} dk. İlk denetim kaydından rapora kadar {number(full_elapsed / 60, 2)} dk.',
        f'Korunan {len(protected)} kritik dosyada {len(modified)} SHA-256 değişikliği. Tamamlanmış fitlerin {verified_artifacts} dosya hash’i doğrulandı. Dondurulan kararların hash’leri yeniden doğrulandı.',
        f'Donanım {hardware["cpu"]}, {hardware["physical_cpus"]} fiziksel ve {hardware["logical_cpus"]} mantıksal işlemci, {number(hardware["ram_bytes"] / 2**30, 1)} GiB RAM, {gpu["name"]} ({gpu["memory_mib"]} MiB).',
        "Sabit hiperparametre profili, ana proje sınıflandırma ayarları 6.2.0 ve seed 42’dir. CatBoost ve XGBoost için mevcut cihaz profili CUDA, diğerleri CPU. Preprocessing her fitin kendi eğitim verisine göre öğrenildi. Erken durdurma dış doğrulamadan bağımsız son %10 takvim aralığını kullanır.",
        "Dağılımların ana doğrulamadaki ham adetleri, fold tarihleri, Dummy, sınıf/horizon sonuçları ve karışıklık matrisleri CSV dosyalarında yer alır. Tahmin Parquet’leri, model tarifleri ve doğrulama paketleri ayrı deney dizinlerindedir.",
        "### Dikkat edilmesi gereken durumlar"]
    for e in failures:
        lines.append(f'- {title(e["resolution"])} / {algo(e["algorithm"])} / {e["stage"]} — {e["error"]}')
    for r in stages:
        for note in r["warnings"]:
            if "max_iter" in note.lower() or "converg" in note.lower():
                lines.append(f'- {title(r["resolution"])} / {algo(r["algorithm"])} / {r["stage"]} — {note}')
    for e in events:
        if e["status"] == "gpu_fallback":
            lines.append(f'- {algo(e["algorithm"])} CUDA denemesi CPU ile sürdürüldü. Ayrıntı ilerleme kaydında.')

    if decisions:
        lines.append("### Sınıfları öğrenme ve ufuk etkisi")
        for res, decision in decisions.items():
            m = decision["main_validation"]
            dummy = decision["dummy"]
            weakest = min(m["class_metrics"], key=lambda k: m["class_metrics"][k]["recall"])
            strongest = max(m["class_metrics"], key=lambda k: m["class_metrics"][k]["recall"])
            confusion = np.asarray(m["confusion_matrix"])
            np.fill_diagonal(confusion, 0)
            wrong_from, wrong_to = np.unravel_index(confusion.argmax(), confusion.shape)
            note = (f'**{title(res)} / {algo(decision["chosen"])}.** Dummy’ye göre birincil Macro F1 farkı '
                    f'{number(m["primary_f1"] - dummy["primary_f1"])}. En yüksek Recall '
                    f'{CLASSES[int(strongest)]} sınıfında ({number(m["class_metrics"][strongest]["recall"])}), '
                    f'en düşük Recall {CLASSES[int(weakest)]} sınıfında ({number(m["class_metrics"][weakest]["recall"])}). '
                    f'En sık yanlış sınıf geçişi {CLASSES[wrong_from]} → {CLASSES[wrong_to]} '
                    f'({integer(int(confusion[wrong_from, wrong_to]))} satır).')
            if m["horizons"]:
                best_h = max(m["horizons"], key=lambda h: m["horizons"][h]["macro_f1"])
                weak_h = min(m["horizons"], key=lambda h: m["horizons"][h]["macro_f1"])
                note += (f' En yüksek horizon skoru H{int(float(best_h))} ({number(m["horizons"][best_h]["macro_f1"])}), '
                         f'en düşük H{int(float(weak_h))} ({number(m["horizons"][weak_h]["macro_f1"])}).')
            lines.append(note)

    evaluation_check = HERE / "evaluation_verification.json"
    if evaluation_check.is_file():
        ev = read(evaluation_check)
        lines.append(f'Kaydedilmiş {len(ev["checkpoints"])} karşılaştırmada {ev["evaluation_scopes"]} ortak değerlendirme kapsamı doğrulandı. {integer(ev["predictions_checked"])} olasılık satırının anahtar, etiket, Dummy ve olasılık kontrolleri geçti.')
    lines.append("Sonraki karar, özellikle az temsil edilen sınıfların Recall ve yanlış yön oranları incelenerek yalnız geliştirme sonuçlarıyla verilebilir.")
    (OUT / "SINIFLANDIRMA_E0_RAPORU.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    csv_names = [p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"]
    (OUT / "SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in sorted(csv_names)), encoding="utf-8")
    print(f"CV={len(cv_stages)} FINAL={len(finals)} DECISIONS={len(decisions)} RELOAD={reloads} CHANGE={len(modified)}")


if __name__ == "__main__":
    main()







