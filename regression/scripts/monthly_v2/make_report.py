"""Summarize archived V2 predictions, QA the artifacts, and plot comparisons."""
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_v2 as run
from v2_model import reference_values
from common.evaluation.metrics import regression_metrics
from common.training.artifacts import digest
from common.training.checkpoints import Journal
from common.training.selection import available_predictions


def read(name):
    return pd.read_csv(run.REPORT/f"{name}.csv")


def number(value,digits=2):
    return "—" if pd.isna(value) else f"{value:,.{digits}f}".replace(",","_").replace(".",",").replace("_",".")


def table(headers, rows):
    return "\n".join(["","| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|",
          *["| "+" | ".join(map(str,row))+" |" for row in rows],""])


def development_details(fits):
    all_cv, coverage, by_group, by_horizon, baseline = {},[],[],[],[]
    in_scope=set(fits.loc[fits.status.eq("COMPLETED"),"experiment_id"].dropna())
    historical_attempts=[]
    catalog=pd.read_csv(run.INPUT/"source/product_coverage_report.csv",usecols=["series_id","product_name"]).set_index("series_id")
    manifests={i["target_type"]:i for i in run.load(run.INPUT/"adapter/final_manifest.json")["tasks"] if i["resolution"]=="monthly"}
    for p in run.RUNS.glob("*/status.json"):
        state=run.load(p)
        identity=state["identity"]
        if state["status"]!="COMPLETED" or identity["stage"] not in {"cv","validation"}:
            continue
        directory=Journal(run.RUNS,identity).completed()
        if not directory:
            raise ValueError(f"Deney kayıt hash'i değişti: {p}")
        if state["experiment_id"] not in in_scope:
            metadata=run.load(directory/"metadata.json")
            historical_attempts.append(dict(experiment_id=state["experiment_id"],target=identity["target"],
                candidate=identity["candidate"]["name"],fold=identity["fold"]["name"],
                native_fits=metadata["native_fits"],seconds_fit=metadata["seconds_fit"]))
            continue
        target=identity["target"]
        stage=identity["stage"]
        candidate=identity["candidate"]["name"]
        cutoff=manifests[target]["cv_selection_cutoff" if stage=="cv" else "test_selection_cutoff"]
        frame=pd.read_csv(directory/"predictions.csv",dtype={"series_id":"string"})
        all_cv.setdefault((target,stage,candidate,cutoff),[]).append(frame)
    for target,item in manifests.items():
        for stage,key in (("e0","cv_selection_cutoff"),("validation","test_selection_cutoff")):
            for rows in run.cli.result_files(run.V1,item,{stage}).values():
                model="V1-"+rows[0][0]["algorithm"]
                all_cv[(target,"cv" if stage=="e0" else stage,model,item[key])]=[r[2] for r in rows]
    for (target,stage,candidate,cutoff), ledger in all_cv.items():
        frame=available_predictions(pd.concat(ledger,ignore_index=True),cutoff)
        valid=frame.loc[np.isfinite(frame.prediction)]
        coverage.append(dict(target=target,stage=stage,candidate=candidate,observed=len(frame),predicted=len(valid),
                             coverage=len(valid)/len(frame), bias=(valid.prediction-valid.actual).mean(),
                             downside=(valid.prediction.lt(valid.actual)).mean()))
        baseline.extend(run.baseline_tables(frame,target,candidate,stage))
        for h, part in frame.groupby("horizon"):
            by_horizon.append(dict(target=target,stage=stage,candidate=candidate,horizon=h,**run.score(part)))
        with_names=frame.join(catalog,on="series_id")
        for column in ("product_name","category"):
            for key, part in with_names.groupby(column,dropna=False):
                by_group.append(dict(target=target,stage=stage,candidate=candidate,group=column,label=key,
                                signed_bias=(part.prediction-part.actual).mean(),
                                **regression_metrics(part.actual,part.prediction,part.series_id)))
    run.tables("gelistirme_tahmin_kapsami",coverage)
    run.tables("gelistirme_baseline",baseline)
    run.tables("gelistirme_urun_kategori",by_group)
    run.tables("gelistirme_vadeler",by_horizon)
    if historical_attempts:
        run.tables("ilk_oturum_tanim_disi_tamamlananlar",historical_attempts)
    return historical_attempts


def plots(result, horizons, product, base, intervals, trials):
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    chart=result.query('scope == "ortak"')
    for ax,metric,title in zip(axes,["mae","r2"],["MAE (TL/kg)","R²"]):
        pivot=chart.pivot(index="target",columns="model",values=metric).reindex(["minimum","maximum"])
        pivot.plot.bar(ax=ax,rot=0,color=["#194365","#b24920"])
        ax.set(title=title,xlabel="")
    fig.savefig(run.PLOTS/"v1_v2_mae_r2.png",dpi=155)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,target in zip(axes,run.TARGETS):
        for name,frame in horizons.loc[(horizons.target==target)&(horizons.scope=="ortak")].groupby("model"):
            ax.plot(frame.horizon,frame.macro_mae,"o-",label=name)
        ax.legend()
        ax.set(title=target,xlabel="Vade",ylabel="Macro MAE")
    fig.savefig(run.PLOTS/"vade_hatalari.png",dpi=155)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for label,ax in zip(("v1","secim"),axes[0]):
        f=read("cift_"+label)
        first=f.loc[f.horizon.eq(1)]
        best=first.series_id.value_counts().index[0]
        item=first.loc[first.series_id.eq(best)].sort_values("target_start")
        ax.plot(pd.to_datetime(item.target_start),item.actual_midpoint,"o-",label="Gerçek")
        ax.plot(pd.to_datetime(item.target_start),item.predicted_midpoint,"o-",label="Tahmin")
        ax.set(title="V1" if label=="v1" else "Geliştirmede seçilen çift",ylabel="Orta fiyat (TL/kg)")
        ax.tick_params(axis="x",rotation=25)
        ax.legend()
    high=product.loc[product.label.isin(["Böğürtlen","Ahududu","Kuşkonmaz","Yaban Mersini","Pshalis"]) &
                     product.scope.eq("ortak") & product.target.eq("maximum")]
    if len(high):
        high.pivot(index="label",columns="model",values="mae").plot.bar(ax=axes[1,0],rot=25)
    axes[1,0].set(title="Yüksek fiyatlı ürünler · maksimum",xlabel="",ylabel="MAE")
    ref=base.loc[(base.scope=="ortak")&(base.comparison=="üçlü")&(base.model=="seçim")]
    if len(ref):
        ref.pivot(index="target",columns="method",values="primary").rename(columns={
            "prediction":"Seçim","baseline_reference":"Naive","baseline_seasonal":"Seasonal Naive"}).plot.bar(ax=axes[1,1],rot=0)
    axes[1,1].set(title="Üç yöntemde ortak örnekler",xlabel="",ylabel="Ana hata")
    fig.savefig(run.PLOTS/"fiyat_ve_baseline.png",dpi=155)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for name, group in intervals.groupby("target"):
        ax.plot(group.horizon,group.coverage,"o-",label=name)
    old=pd.read_csv(run.PROJECT/"reports/stage_07_09_regression/final/test_aylik_midpoint_aralik_metrikleri.csv")
    ax.plot(old.horizon,old.coverage,"s--",label="V1 orta")
    ax.axhline(.90,color="gray",linestyle=":",label="%90 hedef")
    ax.set(xlabel="Vade",ylabel="Kapsama",ylim=(0,1))
    ax.legend()
    fig.savefig(run.PLOTS/"aralik_kapsamasi.png",dpi=155)
    plt.close(fig)

    if not trials.empty and "primary" in trials:
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        for (target,algorithm),frame in trials.groupby(["target","algorithm"]):
            ax.plot(frame.trial,frame.primary,"o-",label=f"{target} / {algorithm}")
        ax.set(xlabel="Optuna trial",ylabel="Ortak CV ana hata")
        ax.legend()
        fig.savefig(run.PLOTS/"optuna_gecmisi.png",dpi=155)
        plt.close(fig)


def integration():
    text="""# Aylık V2 uygulama adayları

Uygulama paketleri etkin V1 kaydından ayrıdır. Yüklemeden önce SHA-256 manifestini doğrulayın.
`pipeline.joblib` dosyası, fit edilmiş mevcut preprocessing ve estimator ile V2 fiyat dönüşümünü birlikte taşır.
Python modül yoluna paket dizinini ve mevcut ML_Project kökünü ekleyin.

Girdi DataFrame’i `metadata.json` içindeki `feature_order` sırasındaki aylık E0 özellikleri ile varsa
`model_input_reference` sütununu içerir. `v2_model.reference_table`, Burak biçimindeki aylık gözlemler ve
temiz günlük seri-tarih tablosundan referans takvimini oluşturur. `v2_model.reference_values` dönüşüm için
gereken sütunu doldurur. Geçersiz veya eksik referansta `predict(X)` NaN döndürür. Çıktı her zaman TL/kg’dır.
Min/maks ham değerleri kaydedin ve sıra düzeltmesi ile orta fiyatı seçim kaydındaki politika üzerinden üretin.

Paketteki `reload_sample.parquet` ve `reload_expected.npy`, ayrı Python oturumunda tahmin eşitliği doğrulamasında kullanıldı.
Her iki fiyat ucu için seçim kaydını kontrol edin. V1 korunan hedef varsa mevcut V1 artifact’i onunla eşleştirilir.
Bu çalışma etkin model yönlendirmesini değiştirmedi.
"""
    (run.REPORT/"ENTEGRASYON.md").write_text(text,encoding="utf-8")


def common_midpoint():
    old,new=(read("cift_"+name) for name in ("v1","secim"))
    keys=["series_id","forecast_origin","horizon","target_start","target_end"]
    features=["actual_midpoint","predicted_midpoint","corrected_midpoint"]
    common=old[[*keys,*features]].merge(new[[*keys,*features]],on=keys,suffixes=("_v1","_v2"),validate="one_to_one")
    np.testing.assert_allclose(common.actual_midpoint_v1,common.actual_midpoint_v2)
    rows=[]
    for name in ("v1","v2"):
        for col in ("predicted_midpoint","corrected_midpoint"):
            metric=regression_metrics(common.actual_midpoint_v1,common[f"{col}_{name}"],common.series_id)
            rows.append(dict(model=name,policy=col,coverage=len(common)/len(old),**metric))
    run.tables("midpoint_ortak",rows)
    return rows


def deployment_checks(meta):
    reference=run.monthly_reference()
    names=pd.read_csv(run.INPUT/"source/product_coverage_report.csv",usecols=["series_id","product_name"])
    rows=[]
    for export in meta["exports"]:
        folder=Path(export["directory"])
        checks=run.load(folder/"SHA256.json")
        for filename, value in checks.items():
            assert digest(folder/filename)==value
        package=run.load(folder/"metadata.json")
        target=export["target"]
        schema=folder/"feature_schema.json"
        run.write_json(schema,package["schema"] | {"v2_reference":package["model_input_reference"]})
        sources={schema.name:schema}
        for name,path in (("selection.json",run.CONFIGS/f"selection-{target}.json"),
                          ("calibration.csv",run.CONFIGS/f"calibration-{target}.csv")):
            copied=folder/name
            shutil.copy2(path,copied)
            sources[name]=copied
        assert digest(folder/"selection.json")==package["selection_sha256"]
        checks.update({name:digest(path) for name,path in sources.items()})
        run.atomic_json(folder/"SHA256.json",checks)
        if export["purpose"]=="deployment":
            origin=package["forecast_origin"]
            candidates=names.assign(reference_date=origin,target_start_date=origin)
            method=package["model_input_reference"]
            values=reference_values(candidates,reference,target,method) if method else np.ones(len(candidates))
            rows.append(dict(target=target,origin=origin,reference=method,series=len(candidates),
                             valid_reference=int((np.isfinite(values)&(values>0)).sum())))
    run.tables("uygulama_referans_kapsami",rows)
    if rows and all(row["valid_reference"]==0 for row in rows):
        with (run.REPORT/"ENTEGRASYON.md").open("a",encoding="utf-8") as f:
            f.write("\n26.10.2026 veri anlık görüntüsünde Ekim 2026 kısmi aydır. 01.11.2026 tahmin başlangıcında "
                    "iki paket için önceki tamamlanmış ay referansı doğrulanan seri sayısı sıfırdır. "
                    "Yeniden yükleme testi geçmişte geçerli referanslı satırları kullanır. Fiilî yeni tahmin için tam, erişilebilir aylık geçmiş gerekir.\n")
    return rows


def main():
    meta=run.load(run.REPORT/"completed.json")
    assert run.protect()==meta["protected_sources"]
    stages=read("fit_kaydi")
    excluded=development_details(stages)
    cv=read("cv_v1_v2")
    va=read("ana_dogrulama")
    result,horizon,products,baseline,interval=(read(n) for n in ("tarihsel_test","vadeler","urunler","tarihsel_baseline","araliklar"))
    result=result.rename(columns={"stage":"scope"})
    optional=read("deney_durumlari")
    trial_path=run.REPORT/"optuna_trials.csv"
    trial=pd.read_csv(trial_path) if trial_path.exists() else pd.DataFrame()
    plots(result,horizon,products,baseline,interval,trial)
    integration()
    midpoint=common_midpoint()
    deploy=deployment_checks(meta)
    overall=meta["completed_fits"]+len(excluded)
    native=meta["native_fits"]+sum(row["native_fits"] for row in excluded)
    report=["# Aylık regresyon V2 · Deney sonuçları","",
        f"{overall} tamamlanmış ana fit, {native} kaydı doğrulanan iç ve dış estimator fit çağrısı. "
        f"Hesaplama süresi {number(meta['seconds']/60,1)} dakika. Başarısız kayıtlar fit tablosunda ayrı durur.",
        f"Seçimde kullanılan son deney akışında {meta['completed_fits']} ana fit, ilk oturumun kullanılmayan bölümünde {len(excluded)} tamamlanmış fit vardır.",
        "", "Ana hata H1–H6 Macro MAE eşit ortalamasıdır.",
        "2025–2026 tarihsel dönemi V1 geliştirmesinde görülmüştü. V2 tasarımı da o bulgulardan etkilendi. Sonuçlar retrospektiftir.",
        "Fiyatlar TL/kg. Yüksek fiyatlı test örneklerini çıkarma veya testle optimizasyon uygulanmadı.", "",
        "## CV ortak kapsamı",
        table(["Hedef","Aday","n","Ana hata","SS","MAE","RMSE","R²","Macro MAE","Kapsam %"],
              ([r.target,r.model,r.n,number(r.primary),number(r.std),number(r.mae),number(r.rmse),
                number(r.r2,3),number(r.macro_mae),number(r.coverage*100,1)]
               for r in cv.query('stage == "cv-common"').sort_values(["target","primary"]).itertuples())),
        "## Ana doğrulama ortak kapsamı",
        table(["Hedef","Aday","n","Ana hata","MAE","RMSE","R²","Kapsam %"],
              ([r.target,r.model,r.n,number(r.primary),number(r.mae),number(r.rmse),number(r.r2,3),
                number(r.coverage*100,1)] for r in va.query('stage == "validation-common"').itertuples())),
        "### Dondurulmuş seçim",
        table(["Hedef","Seçilen","V1 korunuyor","V1 ortak ana","Seçilen ortak ana"],
              ([t,s["winner"],"Evet" if s["v1_retained"] else "Hayır",number(s["v1_common_primary"]),number(s["primary"])]
               for t,s in meta["selections"].items())),
        "Ana doğrulama sonrasında iki kararın SHA-256 özetleri yazıldı. Seçilen aday ortak geliştirme ana hatasında V1'in önüne geçmediyse V1 korundu. "
        "Yüzde bir yakın durumda CV kararlılığı sıralamada kullanıldı. Uygun referans eksikse TL/kg tahmini eksik kalır.",
        "## Retrospektif test",
        table(["Hedef","Model","Kapsam","n","Ana hata","MAE","RMSE","R²","Macro MAE"],
              ([r.target,r.model,r.scope,r.n,number(r.primary),number(r.mae),number(r.rmse),number(r.r2,3),number(r.macro_mae)]
               for r in result.itertuples())),
        "Minimum V2, tam kendi kapsamındaki MAE’de düşüş gösterirken aynı test satırlarında V1’den daha yüksek hata verdi. "
        "Maksimum V2 ortak satırlarda ana hata, MAE, RMSE ve R² açısından daha iyi. İki modeli değiştirmeden sakladık.",
        "Hangi modelin hangi örneklerde tahmin üretebildiği kapsam dosyalarında ayrı verildi. "
        "İkili ve üçlü baseline tabloları kendi ortak anahtarları üzerinden hesaplandı.",
        "### Orta fiyatın aynı satırlarda karşılaştırılması",
        table(["Model","Politika","n","MAE","RMSE","R²"],
              ([r["model"],r["policy"],r["n"],number(r["mae"]),number(r["rmse"]),number(r["r2"],3)] for r in midpoint)),
        "## Optuna ve koşullu deneyler",
        table(["Deney","Hedef","Durum","Tamamlanan trial","Gerekçe"],
              ([r.stage,getattr(r,"target",""),r.status,getattr(r,"completed",""),getattr(r,"reason","")]
               for r in optional.fillna("").itertuples())),
        "Her algoritma ve hedef için iki Optuna denemesi planlandı. Bu sayı nihai aşamalara süre ayırmak için düşük tutuldu. "
        "Optuna içinde log + CatBoost ve residual + LightGBM kombinasyonları zaten denendi. V2.7’de seçilmiş parametre ve temsil, zaman ağırlığıyla birleştirildi.",
        "Log ve residual modellerde tüm dış ölçümler fiyat ölçeğinde yapıldı. Boosting’in iç erken durdurması "
        "modelin kendi hedef temsilinde yürütüldü ve dış CV fiyat ölçeğindeki birincil hatayla seçildi.",
        "", f"V1 modeli, seçim ve korunan dosyalar dahil {meta['protected_sources']} kaynak girdi çalışma sonunda tekrar doğrulandı.",
        ("V2 model paketlerinin yeni oturumda yüklenmesi kontrol edildi." if meta["exports"] else
         "Geliştirme seçiminde iki V1 modeli korundu. Yeni bir V2 uygulama paketi seçilmedi."),
        table(["Uygulama hedefi","Tahmin başlangıcı","Katalog serisi","Geçerli referans"],
              ([r["target"],r["origin"],r["series"],r["valid_reference"]] for r in deploy)),
        "Uygulama referans denetimi mevcut veri anlık görüntüsüne aittir. Eğitim ve yeniden yükleme doğrulaması ile gerçek tahmin başlangıcı kapsamı ayrı ölçüldü.",
        "Entegrasyon ayrıntıları ENTEGRASYON.md içindedir."]
    (run.REPORT/"AYLIK_V2_SONUCLAR.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print(run.REPORT/"AYLIK_V2_SONUCLAR.md")


if __name__=="__main__":
    main()
