"""Render the E-FX results from frozen decisions and completed artifacts."""
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.training.artifacts import digest
from common.training.checkpoints import atomic_json
import final_e0_ml as pure
import fx_train as fx
import run as r

P = r.PROJECT
TAGS = ["daily-minimum", "daily-maximum", "weekly-minimum", "weekly-maximum", "monthly-minimum", "monthly-maximum"]
NAMES = ["Günlük min", "Günlük maks", "Haftalık min", "Haftalık maks", "Aylık min", "Aylık maks"]
NAME = dict(zip(TAGS, NAMES))


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def tab(fields, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [fields, ["---"]*len(fields), *rows])


def bar(data, columns, title, filename, ylabel):
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.78/len(columns)
    x = np.arange(len(data))
    for i, label in enumerate(columns):
        ax.bar(x + (i - (len(columns)-1)/2)*width, data[label], width, label=label)
    ax.set_xticks(x, [NAME.get(label, label) for label in data.index], rotation=12)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=.2)
    if len(columns) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fx.ROOT / "plots" / filename, dpi=155)
    plt.close(fig)


def report():
    result = r.read(r.REPORT/"complete.json")
    source = r.read(fx.ROOT/"source_check.json")
    checks = pd.read_csv(fx.ROOT/"tcmb_bulten_karsilastirma.csv")
    checks.to_csv(r.REPORT/"tcmb_bulten_karsilastirma.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(fx.ROOT/"source_check.json", r.REPORT/"tcmb_dogrulama.json")
    calendar = r.read(r.REPORT/"takvim_kontrolu.json")
    assert calendar == {"kapalı": 106, "yarım gün": 22, "sağ sınır": 1}
    evidence = r.REPORT / "tcmb_bultenleri"
    evidence.mkdir(exist_ok=True)
    for row in checks.loc[checks.status.eq("verified_xml")].itertuples():
        xml = fx.ROOT / "bulletins" / f"{row.date}.xml"
        assert digest(xml) == row.xml_sha256
        shutil.copy2(xml, evidence/xml.name)
    dev = pd.read_csv(r.REPORT/"gelistirme.csv")
    hist = pd.read_csv(r.REPORT/"tarihsel.csv")
    group = pd.read_csv(r.REPORT/"vade_urun_kategori.csv")
    for dimension, key in (("horizon", "vade"), ("series_id", "seri"), ("product_name", "urun"), ("category", "kategori")):
        group.loc[group.dimension.eq(dimension)].to_csv(r.REPORT/f"{key}_sonuclari.csv", index=False, encoding="utf-8-sig")
    prices = []
    for res in r.PHASES:
        for model in ("E0", "E-FX"):
            pair_prices = pd.read_csv(r.REPORT/f"{res}_{model}_min_max_midpoint.csv")
            n_negative = int(pair_prices.negative.sum())
            n_inverted = int(pair_prices.inverted.sum())
            for side in ("min", "max", "midpoint"):
                for variant in ("predicted", "corrected"):
                    stats = r.regression_metrics(pair_prices[f"actual_{side}"], pair_prices[f"{variant}_{side}"],
                                                 pair_prices.series_id)
                    prices.append({"çözünürlük": res, "yöntem": model, "hedef": side, "tahmin": variant,
                                   "ham_negatif_çift": n_negative, "ham_min_max_çelişkisi": n_inverted, **stats})
    pd.DataFrame(prices).to_csv(r.REPORT/"ham_duzeltilmis_fiyat_sonuclari.csv", index=False, encoding="utf-8-sig")
    fit_data = []
    e0_packages = {entry["task"]: entry["packages"] for entry in r.read(
        P/"regression/models/final_e0_ml/manifest.json")["models"]}
    for status in r.RESULT.glob("*/status.json"):
        state = r.read(status)
        if state["status"] == "COMPLETED":
            data = r.read(status.parent / state["attempt"] / "metadata.json")
            stage = state["identity"]["stage"]
            if stage in {"final_test", "deployment"}:
                purpose = "evaluation" if stage == "final_test" else "deployment"
                original = r.read(P/e0_packages[state["identity"]["tag"]][purpose]["path"]/"metadata.json")
                model_meta = next(iter(original["components"].values())) if "components" in original else original
                assert data["training_n"] == model_meta.get("training_n", model_meta.get("training_rows"))
                assert data["fit_cutoff"] == original["fit_cutoff"]
            fit_data.append({"görev": state["identity"]["tag"], "aşama": state["identity"]["stage"],
                             "fold": state["identity"]["split"], "fit_kesimi": data["fit_cutoff"],
                             "eğitim_satırı": data["training_n"], "yerel_fit": data["native_fits"],
                             "iterasyon": data["early_stopping"]["iterations"], "cihaz": data["spec"]["device"],
                             "süre_sn": data["seconds"], "başlangıç": data["started"], "bitiş": data["finished"]})
    pd.DataFrame(fit_data).to_csv(r.REPORT/"fit_sureleri_ve_iterasyonlar.csv", index=False, encoding="utf-8-sig")
    by_cv = dev.loc[dev.stage.eq("cv") & dev.scope.eq("ikili ortak")]
    by_val = dev.loc[dev.stage.eq("validation") & dev.scope.eq("ikili ortak")]
    pair = hist.loc[hist.scope.eq("ikili ortak")]
    baseline = hist.loc[hist.scope.eq("dörtlü ortak")]
    own = hist.loc[hist.scope.eq("kendi")]
    (fx.ROOT/"plots").mkdir(exist_ok=True)
    for metric, ylabel, fname in (("mae", "MAE (TL/kg)", "mae"), ("r2", "R²", "r2"), ("primary", "Birincil hata (TL/kg)", "birincil_hata")):
        chart = pair.pivot(index="task", columns="model", values=metric).reindex(TAGS)
        bar(chart, ["E0", "E-FX"], f"Tarihsel ikili ortak kapsam · {ylabel}", f"{fname}.png", ylabel)
    chart = baseline.pivot(index="task", columns="model", values="primary").reindex(TAGS)
    bar(chart, ["E0", "E-FX", "Naive", "Seasonal Naive"], "Tarihsel dörtlü ortak kapsam", "baseline.png", "Birincil hata (TL/kg)")
    chart = own.pivot(index="task", columns="model", values="coverage").reindex(TAGS)*100
    bar(chart, ["E0", "E-FX"], "Tarihsel tahmin kapsamı", "kapsam.png", "Kapsam (%)")
    chart = pair.pivot(index="task", columns="model", values="primary").reindex(TAGS)
    chart["Değişim"] = 100*(chart.E0-chart["E-FX"])/chart.E0
    bar(chart, ["Değişim"], "Birincil hatada tarihsel iyileşme", "performans_degisim.png", "İyileşme (%)")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for axis, res, title in zip(axes, r.PHASES, ("Günlük", "Haftalık", "Aylık")):
        for task in [tag for tag in TAGS if tag.startswith(res)]:
            block = group.loc[group.task.eq(task) & group.dimension.eq("horizon")].copy()
            block["h"] = block.label.astype(int)
            lined = block.pivot(index="h", columns="model", values="macro_mae")
            axis.plot(lined.index, 100*(lined.E0-lined["E-FX"])/lined.E0, marker="o", label=NAME[task])
        axis.axhline(0, color=".4", linewidth=0.7)
        axis.set_title(title)
        axis.set_xlabel("Vade")
        axis.legend(frameon=False)
    axes[0].set_ylabel("Macro MAE iyileşmesi (%)")
    fig.tight_layout()
    fig.savefig(fx.ROOT/"plots"/"vade_katkisi.png", dpi=155)
    plt.close(fig)

    def entry(frame, task, method):
        return frame.loc[frame.task.eq(task) & frame.model.eq(method)].iloc[0]

    cv_rows, val_rows, test_rows, base_rows, cover_rows, decisions = [], [], [], [], [], []
    for task in TAGS:
        name = NAME[task]
        choice = r.read(r.CONFIG/f"{task}.json")
        candidate = choice["candidate"]
        a, b = [entry(by_cv, task, model) for model in ("E0", "E-FX")]
        cv_rows.append([name, f(a.primary), f(b.primary), f(100*(a.primary-b.primary)/a.primary), a.n,
                        f(a["std"]), f(b["std"])])
        a, b = [entry(by_val, task, model) for model in ("E0", "E-FX")]
        val_rows.append([name, f(a.mae), f(b.mae), f(a.r2, 3), f(b.r2, 3), f(a.primary), f(b.primary), a.n])
        a, b = [entry(pair, task, model) for model in ("E0", "E-FX")]
        test_rows.append([name, choice["specs"][candidate]["algorithm"], f(a.mae), f(b.mae), f(a.rmse),
                          f(b.rmse), f(a.r2, 3), f(b.r2, 3), f(a.primary), f(b.primary), a.n,
                          f(100*(a.primary-b.primary)/a.primary)])
        values = [entry(baseline, task, model) for model in ("E0", "E-FX", "Naive", "Seasonal Naive")]
        base_rows.append([name, *[f(row.primary) for row in values], values[0].n])
        a, b = [entry(own, task, model) for model in ("E0", "E-FX")]
        cover_rows.append([name, f(100*a.coverage), f(100*b.coverage), f(100*(b.coverage-a.coverage)),
                           "Satır çıkarılmadı"])
        rec = "E-FX" if choice["development_decision"] else "E0"
        decisions.append([name, f(choice["cv_gain_pct"]), f(choice["validation_gain_pct"]), rec,
                          "Değerlendirme ve deployment" if rec == "E-FX" else "Değerlendirme"])
    sample = []
    for cur in ("USD", "EUR"):
        value = source[cur]
        count = int(checks[f"{cur}_matches_banknote"].eq(True).sum())
        sample.append([cur, "TCMB ForexSelling", f'{value["first"]}–{value["last"]}', value["compared"],
                       f'{value["matches"]}/{value["compared"]}', "00.00 İstanbul, +1 takvim günü",
                       "Güvenli" if value["matches"] == value["compared"] else "Kullanılmadı", count])
    blocks = [
        "# E-FX döviz kuru denetimi ve regresyon sonuçları",
        "USD ve EUR birlikte eklendi. Etki iki serinin ortak etkisidir. Kararlar geliştirme döneminde hash ile sabitlendi. 2025–2026 test dönemi daha önce görüldüğü için tarihsel değerlendirme retrospektiftir.",
        "## 1. TCMB sütun ve tarih doğrulaması",
        tab(["Kur", "Kaynak", "Doğrulanan dönem", "Karşılaştırılan", "Döviz satış eşleşme", "Kural",
             "Karar", "Efektif satışla tesadüfi eşleşme"], sample),
        "129 hafta içi tarih görünür kur gözleminden yoksundu. Tarihsel kapsamdaki 128 tarihte TCMB XML arşivi 404 döndürdü. Bunların 106'sı Borsa İstanbul takviminde kapalı, 22'si yarım gündür. Son HAL günü olan 26.10.2026 tarihli bülten +1 kuralı nedeniyle paket tahmin başlangıcı aralığının sonrasına düşer. "
        "Resmi kaynak kurun iş günü 15.30’da yayımlandığını ve tatil, hafta sonu ve yarım iş günlerinde belirlenmediğini açıklıyor. "
        "XML satırlarının tarih ve birim alanı denetlendi. Örneklem, tüm geçmiş bültenlerin tek tek denetlendiği anlamına gelmez. "
        "Her iki seri mevcut değerleriyle kullanıldı. Tarih ve değer düzeltmesi veya HAL dosyasına yazma gerekmedi. "
        "Hafta ve ay pencerelerinin önceki denetimde günlük erişilebilir değerlerle eşleştiği doğrulandı. Allowlist yalnız döviz kuru girdilerini içerir. "
        "[TCMB yayın politikası](https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB%2BTR/Main%2BMenu/Temel%2BFaaliyetler/Doviz%2BEfektif/Doviz%2Bve%2BEfektif%2BPiyasalari/Gosterge%2BNiteligindeki%2BKurlar?v=1.0.19) · [Borsa İstanbul tatil takvimi](https://www.borsaistanbul.com/resmi-tatil-gunleri)",
        "## 2. Üç fold CV ikili ortak kapsamı",
        tab(["Görev", "E0 birincil", "E-FX birincil", "İyileşme %", "n", "E0 CV σ", "E-FX CV σ"], cv_rows),
        "## 3. Ana doğrulama ikili ortak kapsamı",
        tab(["Görev", "E0 MAE", "E-FX MAE", "E0 R²", "E-FX R²", "E0 birincil", "E-FX birincil", "n"], val_rows),
        "## 4. Retrospektif ikili ortak kapsam",
        tab(["Görev", "Algoritma", "E0 MAE", "E-FX MAE", "E0 RMSE", "E-FX RMSE", "E0 R²", "E-FX R²",
             "E0 birincil", "E-FX birincil", "n", "İyileşme %"], test_rows),
        "## 5. Retrospektif dörtlü ortak kapsam",
        tab(["Görev", "E0 birincil", "E-FX birincil", "Naive", "Seasonal Naive", "n"], base_rows),
        "## 6. Retrospektif tahmin kapsamı",
        tab(["Görev", "E0 %", "E-FX %", "Fark yüzde puan", "Kur kapsamı etkisi"], cover_rows),
        "Uzun değişim pencerelerinin başlangıcındaki NaN değerler mevcut LightGBM/CatBoost politikasıyla işlendi. Fit kapsamı ve etiket kesimleri eşleşti. Sonuçlar geri dönüştürülmüş TL/kg’dır. Günlük birincil metrik en az dört gözlemli yedi günlük Macro MAE’dir. Haftalık ve aylıkta vadelerin Macro MAE ortalaması kullanılır.",
        "## 7. Dondurulan geliştirme kararları",
        tab(["Görev", "CV iyileşme %", "Ana doğrulama iyileşme %", "Öneri", "E-FX paketi"], decisions),
        "Deployment eşiği ana doğrulamada %1’in üzerinde iyileşme ve CV’de en çok %1 gerilemedir. %1 yakınlıkta mevcut tarif korunur. "
        "Her görevin saf E-FX tarihsel modeli saklanır. Tarihsel veri kararları değiştirmez.",
        "## 8. Fit ve bütünlük",
        f"Temel fit dağılımı {result['stages']}. İç erken durdurma dahil {result['native_fits']} gerçek fit. "
        f"{result['development_e0_reused']} geliştirme ve {result['test_e0_reused']} arşiv tarihsel E0 kaydı yeniden kullanıldı. "
        f"Eşleştirilmiş yeni E0 fit sayısı {result['control_fits']}. Başlangıçtan paket doğrulamasına {result['seconds']/60:.2f} dakika. "
        f"{result['protected']} kaynak dosyanın SHA-256 değeri doğrulandı.",
        "İlk tarihsel çağrı izin listesi şema kontrolünde fit öncesinde durdu. Tarihsel aşama için temiz şema nesnesi kullanıldı ve tamamlanmış CV/ana doğrulama kayıtları kontrol noktalarından korundu.",
        "Ham ve düzeltilmiş min/maks/orta fiyat tahminleri ayrı CSV’lerde bulunur. Model girdisi olarak yalnız tahmin başlangıcında erişilebilen kur bilgileri kullanılır. "
        "Örnek yükleme testleri kayıtlı anlık görüntü üzerinde çalışır. 26.10.2026 sonrası eksik HAL geçmişiyle canlı tahmin üretilmedi.",
    ]
    (r.REPORT/"E_FX_NIHAI_RAPORU.md").write_text("\n\n".join(blocks)+"\n", encoding="utf-8")
    (r.MODELS/"README.md").write_text(
        "# E-FX model paketleri\n\n"
        "Değerlendirme ve deployment dizinleri ayrı amaçlar için hazırlanmıştır. "
        "Modeli yüklemeden önce SHA256.json dosyasını doğrulayın. Paket klasörü ve ML_Project kökü Python modül yolunda olmalıdır.\n\n"
        "feature_schema.json dosyasındaki runtime_inputs sütunlarını kullanın. V3 fiyat referansı ve fiyat geri dönüşümü paket içi "
        "v3_system.py ve v2_model.py dosyalarında bulunur. Kur sütunları fx_allowlist.json dosyasında listelenir. "
        "Her tahmin başlangıcında İstanbul 00.00 itibarıyla en son erişilmiş TCMB gösterge döviz satış bültenini kullanın. "
        "Bülten gününe bir takvim günü ekleyin ve yalnız daha önce erişilebilir olmuş değerleri ileri taşıyın. "
        "Tüm vadelerde aynı tahmin başlangıcına ait kur bilgisi kullanılır.\n\n"
        "reload_input.parquet ve reload_expected.npy, kayıtlı örneğin yeniden yükleme denetimi içindir. "
        "ForecastSystem.predict_at fonksiyonu kaynağın tahmin başlangıcından önceki son günü kapsamasını ister. "
        "Paketler bağımsız deney adayları olarak saklanır.\n", encoding="utf-8")
    print(json.dumps({"cv":cv_rows,"val":val_rows,"test":test_rows,"baseline":base_rows,"coverage":cover_rows,
                      "choices":decisions},ensure_ascii=False,default=int))


def publish():
    sources = ((r.CONFIG,"configs"), (r.REPORT,"reports"), (r.MODELS,"regression/models"),
               (r.RESULT,"regression/results"), (fx.ROOT/"plots","regression/plots"))
    for start, parent in sources:
        end = P/parent/"external_fx"
        for p in start.rglob("*"):
            if p.is_file():
                file = end/p.relative_to(start)
                file.parent.mkdir(exist_ok=True, parents=True)
                if not file.exists():
                    shutil.copy2(p,file)
                assert digest(file) == digest(p), file
    formulas = P/"regression/scripts/external_fx"
    formulas.mkdir(exist_ok=True, parents=True)
    for name in ("fx_source_check.py","fx_fetch_bulletins.ps1","fx_calendar_check.py",
                 "fx_train.py","fx_report.py","final_e0_ml.py"):
        src = Path(__file__).parent/name
        target = formulas/name
        if not target.exists():
            shutil.copy2(src,target)
        assert digest(src) == digest(target)
    manifest = r.read(P/"regression/models/external_fx/manifest.json")
    for pack in manifest["packages"]:
        assert pure.reload_package(Path(pack["folder"])) == pack["sha256"]
    protected = fx.protected()
    atomic_json(P/"reports/external_fx/teslim_dogrulamasi.json",
                {"reloaded": len(manifest["packages"]), "protected": protected, "packages": manifest["packages"]})


if __name__ == "__main__":
    fx.configure()
    if "publish" in sys.argv:
        publish()
    else:
        report()
