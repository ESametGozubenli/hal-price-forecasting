"""Build the V3 report from recorded predictions and training evidence."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run as r
from common.evaluation.metrics import regression_metrics


LABELS={"daily-minimum":"Günlük min","daily-maximum":"Günlük maks","weekly-minimum":"Haftalık min",
        "weekly-maximum":"Haftalık maks","monthly-minimum":"Aylık min","monthly-maximum":"Aylık maks"}


def data(name):
    return pd.read_csv(r.REPORT/f"{name}.csv")


def join(suffix,output):
    paths=sorted(r.REPORT.glob(f"*-{suffix}.csv"))
    if not paths:
        paths=sorted(r.REPORT.glob(f"*_{suffix}.csv"))
    frames=[]
    for file in paths:
        try:
            df=pd.read_csv(file)
            if "task" not in df:
                df["task"]=file.stem.removesuffix("_"+suffix)
            frames.append(df)
        except pd.errors.EmptyDataError:
            pass
    if frames:
        frame=pd.concat(frames,ignore_index=True)
        frame.to_csv(r.REPORT/f"{output}.csv",index=False,encoding="utf-8-sig")
        return frame
    return pd.DataFrame()


def number(value,places=2):
    return "—" if pd.isna(value) else f"{value:.{places}f}".replace(".",",")


def grid(headers,rows):
    return "\n".join(["","| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|",
        *["| "+" | ".join(map(str,row))+" |" for row in rows],""])


def transformed_details():
    from common.training.checkpoints import Journal
    from common.training.selection import available_predictions
    items={f"{i['resolution']}-{i['target_type']}":i for i in r.read(r.INPUT/"adapter/final_manifest.json")["tasks"]}
    rows=[]
    for status in r.RESULT.glob("*/status.json"):
        saved=r.read(status)
        key=saved["identity"]
        spec=key["spec"]
        if saved["status"]!="COMPLETED" or key["stage"]!="cv" or spec["representation"]=="nominal":
            continue
        path=Journal(r.RESULT,key).completed()
        assert path is not None
        metadata=r.read(path/"metadata.json")
        item=items[key["tag"]]
        frame=available_predictions(pd.read_csv(path/"predictions.csv",dtype={"series_id":"string"}),
                                    item["cv_selection_cutoff"])
        for horizon,part in frame.groupby("horizon"):
            for baseline,col in r.CHANNEL.items():
                matched=part.loc[np.isfinite(part[["actual","prediction",col]].to_numpy()).all(axis=1)]
                model=regression_metrics(matched.actual,matched.prediction,matched.series_id)
                ref=regression_metrics(matched.actual,matched[col],matched.series_id)
                rows.append(dict(task=key["tag"],candidate=metadata["label"],representation=spec["representation"],
                                 fold=key["split"],horizon=int(horizon),baseline=baseline,eligible=len(part),
                                 valid_predictions=int(part.prediction.notna().sum()),common_n=model["n"],
                                 model_macro_mae=model["macro_mae"],baseline_macro_mae=ref["macro_mae"],
                                 model_mae=model["mae"],baseline_mae=ref["mae"]))
    r.csv("donusum_horizon_baseline",rows)


def plots(history,horizons,baseline,coverage,optuna):
    folder=r.OUTPUT/"plots"
    folder.mkdir(exist_ok=True)
    fig,ax=plt.subplots(2,1,figsize=(11,7),layout="constrained")
    for a,m,label in zip(ax,("mae","r2"),("MAE (TL/kg)","R²")):
        panel=history.loc[history.scope.eq("all_common")].pivot(index="task",columns="version",values=m)
        panel=panel.reindex(LABELS).rename(index=LABELS)
        panel.plot.bar(ax=a,rot=0,color={"V1":"#174361","V2":"#75945b","V3 E0":"#bd4e31"})
        a.set(ylabel=label,xlabel="",title="Aynı tarihsel örnekler")
        a.legend(title="")
    fig.savefig(folder/"v1_v2_v3.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(11,9),layout="constrained")
    for ax,(task,label) in zip(axes.flat,LABELS.items()):
        for version,part in horizons.loc[(horizons.task==task)&(horizons.scope=="matched_V3")].groupby("version"):
            ax.plot(part.horizon,part.macro_mae,"o-",label=version)
        ax.set(title=label,xlabel="Vade",ylabel="Macro MAE")
        ax.legend()
    fig.savefig(folder/"vade_hatalari.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained")
    b=baseline.loc[baseline.version.eq("V3 E0")&baseline.scope.eq("own")&baseline.comparison.eq("üçlü")]
    b.pivot(index="task",columns="column",values="primary").reindex(LABELS).rename(index=LABELS,
        columns={"prediction":"V3 E0","baseline_reference":"Naive","baseline_seasonal":"Seasonal Naive"}).plot.bar(ax=axes[0],rot=0)
    axes[0].set(title="Üçlü ortak baseline karşılaştırması",ylabel="Ana hata",xlabel="")
    coverage.pivot(index="task",columns="level",values="coverage").reindex(LABELS).rename(index=LABELS).plot.bar(ax=axes[1],rot=0)
    axes[1].set(title="Birincil tahmin ve yedekle kapsam",ylabel="Oran",xlabel="",ylim=(0,1.08))
    fig.savefig(folder/"baseline_kapsam.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(11,8),layout="constrained")
    products=pd.read_csv(r.INPUT/"source/product_coverage_report.csv",usecols=["series_id","product_name"]).set_index("series_id")
    for ax,(task,label) in zip(axes.flat,LABELS.items()):
        part=data(task+"_predictions").query("horizon == 1")
        series=part.series_id.value_counts().index[0]
        subset=part.loc[part.series_id.eq(series)].sort_values("target_start")
        when=pd.to_datetime(subset.target_start)
        ax.plot(when,subset.actual,label="Gerçek")
        ax.plot(when,subset.prediction,label="V3 E0")
        ax.set(title=label+" · "+str(products.loc[series,"product_name"]),ylabel="TL/kg")
        ax.tick_params(axis="x",rotation=20)
        ax.legend()
    fig.savefig(folder/"gercek_tahmin.png",dpi=150); plt.close(fig)
    if len(optuna):
        fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
        for task,group in optuna.loc[optuna.state.eq("COMPLETE")].groupby("task"):
            ax.plot(group.trial,group.objective,"o-",label=LABELS[task])
        ax.set(title="Optuna sabit ortak kapsam",xlabel="Trial",ylabel="Birincil hata")
        ax.legend(ncol=2)
        fig.savefig(folder/"optuna.png",dpi=150); plt.close(fig)


def main():
    done=r.read(r.REPORT/"complete.json")
    h=data("historical")
    v=data("horizons")
    baselines=data("baselines")
    scope=data("fallback")
    fits=data("fits")
    ensemble=join("ensemble","ensemble_gelistirme")
    transformation=join("cv","cv_karsilastirma")
    effects=join("incremental","ozellik_optuna_katkisi")
    optimization=join("optuna","optuna_trial")
    validations=join("validation","ana_dogrulama")
    old=data("yeniden_kullanilan_foldlar")
    choices={key:r.read(r.CONFIG/(key+".json")) for key in LABELS}
    transformed_details()
    plots(h,v,baselines,scope,optimization)
    rowset=h.loc[h.scope.eq("all_common")].set_index(["task","version"])
    head=[]
    for key,label in LABELS.items():
        records=[rowset.loc[(key,version)] if (key,version) in rowset.index else None
                 for version in ("V1","V2","V3 E0")]
        mae=[number(row.mae) if row is not None else "—" for row in records]
        r2=[number(row.r2,3) if row is not None else "—" for row in records]
        head.append([label,*mae,"—",*r2,"—",choices[key]["rule"]["label"],number(100*records[-1].coverage,1)+"%"])
    report=["# HAL fiyat tahmini · V3 regresyon sonuçları",
        grid(["Görev","V1 MAE","V2 MAE","V3 E0 MAE","V3 E3 MAE","V1 R²","V2 R²","V3 E0 R²","V3 E3 R²",
              "Seçilen sistem","Ortak örnek kapsamı"],head),
        "Özet tablosu her görevde mevcut bütün sürümlerin aynı geçerli test örneklerini kullanır. V2 yalnız aylıktır. E3 için ölçülmüş skor bulunmuyor.",
        "2025–2026 tarihsel dönemi V1 ve V2 geliştirmesinde görülmüştü. Bu sonuçlar retrospektiftir. Bağımsız performans için yeni HAL verisiyle ileri tarih değerlendirmesi gerekir.",
        "",
        "## Altı sistemin seçim gerekçesi",
        grid(["Görev","Seçilen sistem","V1","CV sistem hatası","Ana doğrulama V1 (tam)","Ana doğrulama seçim (tam)"],
            ([LABELS[k],v["rule"]["label"],v["development_reference"]["v1"],number(v["chosen"]["cv_system"]),
              number(float(validations.loc[(validations.task==k)&
                  (validations.candidate==v["development_reference"]["v1"]),"validation_system"].iloc[0])),
              number(v["chosen"]["validation_system"])] for k,v in choices.items())),
        "Seçim tarihi korunarak nominal arşiv kapsamı ve fallback ile sağlanabilen kapsam birlikte puanlandı. "
        "Yakınlık sınırı %1, istatistiksel eşdeğerlik testi değildir. Ağırlık denemeleri ve seçim hedefleri geliştirme verisindedir.",
        "Tablodaki ana doğrulama sütunlarında iki sistem de V1'in geçerli tam satır kümesinde puanlanır. Birincil adayın kendi ve V1 ile ortak kapsam skorları ana doğrulama CSV'sindedir.",
        "",
        "## Kendi kapsamındaki tarihsel sonuçlar",
        grid(["Görev","Sürüm","n","Kapsam %","Ana hata","MAE","RMSE","R²","Macro MAE"],
             ([LABELS[x.task],x.version,x.n,number(x.coverage*100,1),number(x.primary),number(x.mae),number(x.rmse),
               number(x.r2,3),number(x.macro_mae)] for x in h.query('scope == "own"').itertuples())),
        "## Fallback ile kapsam",
        grid(["Görev","Birincil kapsam %","Yedekli kapsam %","Yedek kullanılan satır"],
            ([LABELS[k],number(f.iloc[0].coverage*100,1),number(f.iloc[-1].coverage*100,1),int(f.iloc[-1].fallback_used)]
             for k,f in scope.groupby("task",sort=False))),
        "## V3 aşamaları ve kayıtlar",
        f"{done['new_outer']} tamamlanmış yeni dış fit, {done['native_fits']} doğrulanmış iç ve dış fit çağrısı, "
        f"{len(old)} yeniden kullanılan V1/V2 geliştirme fold'u. Başlangıçtan tarihsel doğrulamanın kapanışına "
        f"{number(done['duration_seconds']/60,1)} dakika. {done['protected']} korunan kaynak hash'i eşleşti.",
        "E3 kaynak ve izin listesi denetimleri tamamlandı. İlk-yayımlanan tarihsel motorin değerleri ve revizyon zinciri eksik olduğundan E3 eğitimi kapatıldı.",
        "",
        grid(["Görev","Değişiklik","Referans aday","Yeni aday","Ortak önce","Ortak sonra"],
             ([LABELS.get(z.task,z.task),z.stage,z.base,z.candidate,number(z.base_primary),number(z.new_primary)]
              for z in effects.itertuples())),
        "Ensemble tablosundaki sabit 0 / 25 / 50 / 75 / 100 ızgarası ve öğrenilmiş son ağırlıklar geliştirme taramasıdır. "
        "Kronolojik ağırlık satırlarında önceki fold'un erişilebilir etiketleri kullanıldı. Bileşen adayı taraması aynı CV döneminden yararlandığı için bu özet bağımsız bir model performansı sayılmaz.",
        "",
        "## Ayrıntılı tablolar",
        "- V1 ve V2 kayıtlarıyla birlikte hedef dönüşümleri, kapsam, referans kaybı ve vade bazlı baseline katkısı · `cv_karsilastirma.csv`, `donusum_horizon_baseline.csv`",
        "- Ensemble ağırlıkları ve fold skoru · `ensemble_gelistirme.csv`",
        "- Özellik etkisi, Optuna trial ve optimizasyon katkısı · `ozellik_optuna_katkisi.csv`, `optuna_trial.csv`",
        "- E3 kapsamı, kaynak ve beklenen kanıt · `e3_kapsam.csv`, `e3_kaynaklar.csv`, `E3_DENETIMI.md`",
        "- Ana doğrulama ve seçim · `ana_dogrulama.csv`, ayrı seçim JSON ve SHA-256 kayıtları",
        "- Kendi, ikili ve bütün yöntemler ortak örneği · `historical.csv`",
        "- H1–H7/H4/H6, baseline, ürün/kategori ve fiyat tutarlılığı · `horizons.csv`, `baselines.csv`, `product_category.csv`, `price_consistency.csv`, `midpoint_common.csv`",
        "- Aylık ampirik aralık, ham/düzeltilmiş fiyatlar ve yedek kullanım kimliği · `intervals.csv`, satır bazlı tahmin dosyaları",
        "- Fit süreleri, RAM/VRAM, cihaz ve hatalar · `fits.csv`",
        "- Paket ve yeniden yükleme sonucu · `packages.csv`, `components.csv`"]
    (r.REPORT/"V3_NIHAI_RAPOR.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    integration="""# V3 entegrasyon sözleşmesi

Mevcut aktif yönlendirme V1/V2 kayıtlarındadır. V3 adayını değerlendirmek için önce paket SHA-256 manifestini doğrulayın.
`pipeline.joblib` seçilmiş sistemin gerekli fit edilmiş bileşenleri, özellik kuralları, fiyat dönüşümü, ensemble ve yedek politikasını taşır.
Yüklemede V3 paket klasörü ve ana projenin `common` modülleri Python modül yolunda bulunmalıdır.

`feature_schema.json` içindeki `runtime_inputs` sütunlarını, karar tarihinde erişilebilir Burak v17.1 E0 girdileri ve kayıtlı Naive/Seasonal fiyat referanslarıyla üretin. `v3_system.reference_inputs` günlük son bilinen fiyatı, haftalık log modelinin son yedi günlük en az dört gerçek gözlemini ve aylık tamamlanmış uygun ayı üretir. Günlük ve haftalık Seasonal Naive alanını mevcut Burak üreticisinden alın. Aylık kaynak tablosunu `v2_model.reference_table` ile kurun.

`predict_at(X, origin=..., latest_data_date=..., resolution=...)` kaynak anlık görüntüsünün son kapsadığı takvim gününü alır ve TL/kg tahminiyle model kimliği döndürür. Eksik referansta yalnız sözleşmeyi karşılayan nominal V1 girdileriyle yedek kullanılabilir. Desteklenmeyen seri belirgin bir durum koduyla döner. 26.10.2026 anlık görüntüsü Ekim ayını tamamlamaz ve 01.11.2026 için güncel bir aylık özellik girdisi sayılmaz. Önce güncel HAL veri sözleşmesini tamamlayın.

Değerlendirme paketleri kronolojik test kesimine, uygulama paketleri mevcut kaynak kesimine aittir. Test paketini deployment olarak yüklemeyin. Minimum ve maksimum ayrı çalışır. Ham değerleri saklayıp dondurulmuş politikayla sıralama düzeltmesini ve orta fiyatı hesaplayın. E3 girdisi kullanılmaz.
"""
    (r.REPORT/"ENTEGRASYON.md").write_text(integration,encoding="utf-8")
    print(r.REPORT/"V3_NIHAI_RAPOR.md")


if __name__=="__main__":
    main()
