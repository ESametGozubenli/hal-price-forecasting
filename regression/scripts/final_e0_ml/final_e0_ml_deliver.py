"""Build the Turkish E0 report, publish new directories, and verify published packages."""
from pathlib import Path
import shutil
import sys

import pandas as pd

from common.training.artifacts import digest
from common.training.checkpoints import atomic_json
import final_e0_ml as e0
import run as r


def display(value, digits=2):
    if pd.isna(value):
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def table(fields, rows):
    return "\n".join("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
                     for row in [fields, ["---"] * len(fields), *rows])


def metric_row(values):
    return [values["n"], *[display(values[k], 3 if k == "r2" else 2)
                           for k in ("mae", "rmse", "r2", "macro_mae", "primary")]]


def collect_monthly_proof():
    ledger = pd.read_csv(e0.PROJECT / "reports/monthly_v2/fit_kaydi.csv")
    records = {}
    for tag, label in e0.RECIPES.items():
        if not tag.startswith("monthly"):
            continue
        target = tag.split("-")[1]
        key = ledger.loc[ledger.target.eq(target) & ledger.candidate.eq(label)
                         & ledger.stage.isin(["cv", "validation"]) & ledger.status.eq("COMPLETED")]
        entries = []
        for row in key.itertuples():
            state_path = r.V2 / row.experiment_id / "status.json"
            state = r.read(state_path)
            assert state["identity"]["candidate"]["name"] == label
            archive = r.Journal(r.V2, state["identity"]).completed()
            assert archive is not None
            entries.append({"stage": row.stage, "fold": row.fold, "file": e0.relative(state_path),
                            "sha256": digest(state_path), "predictions_sha256": state["files"]["predictions.csv"]})
        assert len(entries) == 4 and sum(x["stage"] == "cv" for x in entries) == 3
        records[tag] = entries
    atomic_json(r.REPORT / "aylik_gelistirme_dogrulamasi.json", records)


def report():
    completion = r.read(r.REPORT / "tamamlandi.json")
    package_manifest = r.read(r.MODELS / "manifest.json")
    gate = r.read(r.CONFIG / "freeze_sha256.json")
    historical = pd.read_csv(r.REPORT / "tarihsel_sonuclar.csv")
    fit_log = pd.read_csv(r.REPORT / "fit_kaydi.csv")
    horizons = pd.read_csv(r.REPORT / "vade_sonuclari.csv")
    e3 = pd.read_csv(e0.OLD_REPORTS / "e3_kaynaklar.csv")
    provenance = []
    for row in e3.itertuples():
        status = ("Koşullu aday. +1 gün ve son erişilebilir iş günü kuralı yayın politikasıyla uyumlu. "
                  "İlk bülten değerleri ve revizyonlar satır bazında doğrulanmadı."
                  if row.variable in {"USD", "EUR"} else
                  "Kapalı. İlk bildirim, yürürlük, düzeltme tarihçesi ve son değeri taşıma doğrulanmadı.")
        provenance.append([row.variable, row.source, row.source_start, row.source_end, status])
    collect_monthly_proof()
    metrics = ["n", "MAE", "RMSE", "R²", "Macro MAE", "Birincil hata"]
    methods, cv, validation, cutoffs, recipes, deliveries, coverage = [], [], [], [], [], [], []
    for entry in package_manifest["models"]:
        task = entry["task"]
        label = entry["candidate"]
        record = r.read(r.CONFIG / f"{task}.json")
        spec = record["specs"][label]
        assert digest(r.CONFIG / f"{task}.json") == gate["choices"][f"{task}.json"]
        methods.append([task, label, spec["algorithm"], spec["representation"], spec["reference"],
                        len(record["feature_order"]), spec["decay"], record["fixed_iterations"][label]])
        for stage, rows in (("cv", cv), ("validation", validation)):
            values = record["development_metrics"][stage]
            rows.append([task, *metric_row(values["own"])])
        cutoffs.append([task, entry["packages"]["evaluation"]["cutoff"], entry["packages"]["deployment"]["cutoff"]])
        deliveries.append([task, f'`{entry["packages"]["evaluation"]["path"]}/pipeline.joblib`',
                           f'`{entry["packages"]["deployment"]["path"]}/pipeline.joblib`'])
        recipes.append({"task": task, "candidate": label, "selection_path": f"configs/final_e0_ml/{task}.json",
                        "selection_sha256": gate["choices"][f"{task}.json"],
                        "features": record["feature_order"], "fixed_iterations": record["fixed_iterations"][label],
                        "algorithm": spec["algorithm"], "parameters": spec["params"],
                        "representation": spec["representation"], "reference": spec["reference"],
                        "ratios": spec.get("ratios", []), "preprocessing": spec["preprocessing"],
                        "sample_weight_decay": spec["decay"], "dataset_sha256": record["source_hash"],
                        "cv_selection_cutoff": record["cv_selection_cutoff"],
                        "validation_selection_cutoff": record["validation_selection_cutoff"],
                        "historical_fold": record["historical_fold"], "deployment": record["deployment"]})
        scores = historical.loc[historical.task.eq(task) & historical.scope.eq("Kendi kapsamı")
                                & historical.model.eq("Saf E0 ML")].iloc[0]
        coverage.append([task, *["%" + display(100 * record["development_metrics"][stage]["coverage"], 1)
                                 for stage in ("cv", "validation")], "%" + display(scores.coverage * 100, 1)])
    atomic_json(r.CONFIG / "E0_E3_REFERANS_MANIFESTI.json", {
        "scope": "pure_E0", "frozen_at": gate["frozen_at"], "freeze_sha256": digest(r.CONFIG / "freeze_sha256.json"),
        "choices": recipes, "e3_training_started": False})
    text = ["# Nihai saf E0 ML sonuçları",
            "Altı aday, tarihsel değerlendirme yapılmadan önce ayrı seçim dosyaları ve SHA-256 manifestiyle sabitlendi. "
            "Bu paketler saf ML tahminleri üretir. Eksik fiyat referanslarında tahmin kapsamı düşebilir. "
            "2025–2026 dönemi önceki çalışmalarda görüldüğü için tarihsel sonuçlar retrospektiftir.",
            f"Çalışma {completion['elapsed_seconds'] / 60:.2f} dakika sürdü. Dört tarihsel ve dört deployment refiti tamamlandı. "
            f"Toplam {completion['native_fits']} gerçek fit yapıldı. Erken durdurma için ayrı fit yapılmadı çünkü refit iterasyonları "
            "mevcut CV kayıtlarının medyanıyla sabitlendi. Aylık iki modelin arşiv paketleri yeniden kullanıldı.",
            "İlk deployment çağrısı, mevcut V3 yardımcı betiğindeki eksik içe aktarma bağlantısı nedeniyle fit başlamadan durdu. "
            "Bağlantı ayrı çalışma betiğinde düzeltildi ve tamamlanmış tarihsel fit kontrol noktasından yeniden kullanıldı.",
            "## 1. Model tarifleri",
            table(["Görev", "Aday", "Algoritma", "Hedef", "Referans sütunu", "Özellik sayısı", "Zaman ağırlığı",
                   "Refit iterasyonu"], methods),
            "## 2. CV sonuçları",
            "Üç fold’un birleştirilmiş, etiketleri erişilebilir ve modelin tahmin üretebildiği satırları. Birincil hata üç fold’un ortalamasıdır.",
            table(["Görev", *metrics], cv),
            "## 3. Ana doğrulama",
            "Seçim kesim tarihinde etiketi erişilebilir ve modelin tahmin üretebildiği satırlar.",
            table(["Görev", *metrics], validation)]
    for title, scope, include in (
        ("4. Tarihsel test", "Kendi kapsamı", ["Saf E0 ML"]),
        ("5. V1 ve saf E0", "V1 ve E0 ortak", ["V1 saf ML", "Saf E0 ML"]),
        ("6. V1, saf E0 ve baseline", "Dört yöntem ortak", ["V1 saf ML", "Saf E0 ML", "Naive", "Seasonal Naive"]),
    ):
        selection = historical.loc[historical.scope.eq(scope) & historical.model.isin(include)]
        text.extend([f"## {title}", f"Örnek kapsamı **{scope}**. Kapsamın paydası V1 tarihsel değerlendirme satırlarıdır.",
                     table(["Görev", "Yöntem", "Kapsam", *metrics],
                           [[row["task"], row["model"], "%" + display(100 * row["coverage"], 1), *metric_row(row)]
                            for _, row in selection.iterrows()])])
    text.extend(["## 7. Tahmin kapsamı",
                 "Payda, ilgili aşamanın mevcut geçerli etiket kümesidir. Test paydası V1 tarihsel satır sayısıdır.",
                 table(["Görev", "CV", "Ana doğrulama", "Tarihsel test"], coverage),
                 "## 8. Vade bazlı performans",
                 "Her vadenin modelin tahmin üretebildiği kendi tarihsel satırları. Ortak kapsam ve ürün/kategori dökümleri ayrı CSV’lerdedir.",
                 table(["Görev", "Vade", "n", "MAE", "RMSE", "R²", "Macro MAE"],
                       [[row.task, row.horizon, row.n, display(row.mae), display(row.rmse), display(row.r2, 3),
                         display(row.macro_mae)] for row in horizons.loc[horizons.scope.eq("Kendi kapsamı")].itertuples()]),
                 "## 9. Dondurulan Optuna parametreleri",
                 table(["Görev", "Aday", "Kayıtlı parametreler"],
                       [[entry["task"], entry["candidate"], ", ".join(f"`{k}={v}`" for k, v in entry["parameters"].items())]
                        for entry in recipes]),
                 "## 10. Paket konumları",
                 "Yollar ML_Project köküne göredir. Sekiz yeni paket ve dört arşiv paketi ayrı Python süreçlerinde aynı tahminleri üretti.",
                 table(["Görev", "Tarihsel değerlendirme", "Deployment"], deliveries),
                 table(["Görev", "Değerlendirme fit kesimi", "Deployment fit kesimi"], cutoffs),
                 "## Dış ekonomik etken hazırlığı",
                 "Karar mevcut E3 denetimine dayanır. Kurlarla motorinin kanıt durumu ayrı değerlendirildi. E3 eğitimi başlatılmadı.",
                 table(["Değişken", "Kaynak", "Başlangıç", "Bitiş", "Karar"], provenance),
                 "## Refit kaydı",
                 table(["Görev", "Paket", "Fit", "Satır", "İterasyon", "Fit süresi (sn)"],
                       [[row.task, row.phase, row.fits, row.n, row.iterations, display(row.seconds)]
                        for row in fit_log.itertuples()]),
                 "Ana doğrulama ve CV ölçümleri kayıtlı geliştirme tahminlerindendir. Ayrıntılı test tahminleri, vade ve ürün/kategori metrikleri rapor klasöründe bulunur. "
                 "Güncel deployment veri kesimi 26.10.2026’dır. Uygulamada tahmin günü için gerekli güncel kaynak kapsamı ayrıca doğrulanır."])
    (r.REPORT / "NIHAI_E0_SAF_ML_RAPORU.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    readme = [
        "# Saf E0 model paketleri",
        "`manifest.json` altı tarif için değerlendirme ve deployment paket yollarını ML_Project köküne göre gösterir. "
        "Aylık yollar SHA-256 ile doğrulanmış mevcut V2 paketlerini işaret eder.",
        "Her paketin `SHA256.json` kaydını doğrulayın. Paket klasörünü ve ana proje kökünü Python modül yoluna ekleyin. "
        "Kütüphane sürümleri ve fit kesimi `metadata.json` dosyasındadır. "
        "Eğitilmiş preprocessing ve regresyon bileşenleri `pipeline.joblib` içinde birlikte saklanır.",
        "Günlük ve haftalık modeller için `feature_schema.json` içindeki `runtime_inputs` sütunlarını hazırlayın. "
        "`v3_system.reference_inputs` erişilebilir son günlük fiyatı veya haftalık hareketli ortalamayı oluşturur. "
        "Eksik fiyat referansı olan satırlarda regresyon tahmini NaN döner. Güncel kaynak denetimli arayüz `predict_at` fonksiyonudur.",
        "Aylık paketlerde `v2_model.reference_table` ile tamamlanmış aylık gözlemler dizinlenir. "
        "`reference_values` seçilen tarifin referans serisini üretir. "
        "`MonthlyPriceModel.predict` residual hedef için referans artı model çıktısını, log hedef için referans çarpı model çıktısının üstelini döndürür.",
        "Yükleme kontrolü için paketteki `reload_input.parquet` ya da V2 `reload_sample.parquet` dosyası ile tahmin üretin. "
        "`reload_expected.npy` önceki kayıtla karşılaştırmaya yarar. Tarihsel ve deployment paketlerini kendi kullanım amacı için seçin.",
    ]
    (r.MODELS / "README.md").write_text("\n\n".join(readme) + "\n", encoding="utf-8")


def publish():
    for folder, target in ((r.CONFIG, "configs"), (r.MODELS, "regression/models"),
                           (r.REPORT, "reports"), (r.RESULT, "regression/results")):
        root = e0.PROJECT / target / "final_e0_ml"
        for local in folder.rglob("*"):
            if not local.is_file():
                continue
            dest = root / local.relative_to(folder)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(local, dest)
            assert digest(local) == digest(dest), dest
    scripts = e0.PROJECT / "regression/scripts/final_e0_ml"
    scripts.mkdir(parents=True, exist_ok=True)
    for filename in ("final_e0_ml.py", "final_e0_ml_deliver.py",
                     "saf_ml_karsilastirma.json", "saf_ml_karsilastirma_daily-minimum.json"):
        source = Path(__file__).parent / filename
        dest = scripts / filename
        if not dest.exists():
            shutil.copy2(source, dest)
        assert digest(source) == digest(dest), dest
    manifest = r.read(e0.PROJECT / "regression/models/final_e0_ml/manifest.json")
    freeze_file = e0.PROJECT / "configs/final_e0_ml/freeze_sha256.json"
    assert manifest["freeze_sha256"] == digest(freeze_file)
    freeze = r.read(freeze_file)["choices"]
    reference_file = freeze_file.parent / "E0_E3_REFERANS_MANIFESTI.json"
    reference = r.read(reference_file)
    assert reference["freeze_sha256"] == digest(freeze_file)
    assert len(reference["choices"]) == 6 and not reference["e3_training_started"]
    for entry in reference["choices"]:
        assert entry["selection_sha256"] == freeze[f"{entry['task']}.json"]
    tested = []
    for entry in manifest["models"]:
        name = f"{entry['task']}.json"
        assert entry["selection_sha256"] == digest(freeze_file.parent / name) == freeze[name]
        for purpose, pack in entry["packages"].items():
            directory = e0.PROJECT / pack["path"]
            assert digest(directory / "SHA256.json") == pack["manifest_sha256"]
            assert e0.reload_package(directory) == pack["sha256"]
            metadata = r.read(directory / "metadata.json")
            if entry["task"].startswith("monthly"):
                assert metadata["candidate"]["name"] == entry["candidate"]
            else:
                assert metadata["rule"] == {"kind": "model", "label": entry["candidate"]}
                assert metadata["selection_sha256"] == entry["selection_sha256"]
            tested.append({"task": entry["task"], "purpose": purpose, "path": pack["path"], "status": "passed"})
    protected = e0.protected_sources()
    atomic_json(e0.PROJECT / "reports/final_e0_ml/teslim_dogrulamasi.json",
                {"frozen_models": len(freeze), "protected_files": protected, "reloaded_packages": tested,
                 "e0_reference_manifest_sha256": digest(reference_file)})
    print(f"Teslim doğrulandı. {len(tested)} paket ve {protected} korunan dosya.")


if __name__ == "__main__":
    e0.configure()
    if len(sys.argv) > 1 and sys.argv[1] == "publish":
        publish()
    else:
        report()
