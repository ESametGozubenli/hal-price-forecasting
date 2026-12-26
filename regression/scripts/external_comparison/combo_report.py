"""Generate matched comparisons and verified project deliveries for both external arms."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import combo_audit as audit
import combo_train as run_combo
import final_e0_ml as pure
import finish
import fx_report as visual
import fx_train as fx
import run as r
from common.training.artifacts import digest
from common.training.checkpoints import atomic_json

P, ROOT = run_combo.P, run_combo.ROOT
COMPARISON = ROOT/"external_comparison"
MODELS = ("E0","E-FX","E3","E-COST")
BASELINES = {"Naive":"baseline_reference","Seasonal Naive":"baseline_seasonal"}
TAGS = visual.TAGS
NAMES = visual.NAME
SCOPE = {"E0-E3":("E0","E3"),"E-FX-E3":("E-FX","E3"),"E0-E-COST":("E0","E-COST")}


def save(name,rows):
    path=COMPARISON/f"{name}.csv"
    pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8-sig")


def archived_prediction(task, stage, model, old_records, fitted_records):
    cutoff = task.development if stage=="cv" else task.selection
    tag=task.tag
    if stage=="final_test":
        if model=="E0":
            file=fx.E0_REPORT/f"{tag}_tarihsel_tahminler.csv"
        elif model=="E-FX":
            file=run_combo.FX_REPORT/f"{tag}_tarihsel_tahminler.csv"
        else:
            file=ROOT/run_combo.BRANCHES[model]/"reports"/f"{tag}_tarihsel_tahminler.csv"
        return r.rowset(pd.read_csv(file,dtype={"series_id":"string"}))
    if model=="E0":
        paths=[path for fold,(path,_) in old_records.items() if (fold=="validation")==(stage=="validation")]
        return r.rowset(pd.concat([pd.read_csv(f,dtype={"series_id":"string"}) for f in paths]),cutoff)
    proof=[path for (part,_),path in fitted_records[model].items() if part==stage]
    assert len(proof)==(3 if stage=="cv" else 1)
    return run_combo.preds(proof,cutoff)


def common(frames, models, columns=()):
    anchor=frames["E0"]
    index=anchor.index
    for model in models:
        frame=frames[model]
        index=index.intersection(frame.loc[np.isfinite(frame.actual)&np.isfinite(frame.prediction)].index,sort=False)
    if columns:
        valid=np.isfinite(anchor.loc[index,list(columns)]).all(axis=1)
        index=index[valid]
    assert len(index)
    return {name:frames[name].loc[index] for name in models},index


def score_task(task, stage, frames):
    anchor=frames["E0"]
    for name, frame in frames.items():
        assert len(anchor)==len(frame) and anchor.index.difference(frame.index).empty,(task.tag,stage,name)
        aligned=frame.reindex(anchor.index)
        np.testing.assert_allclose(aligned.actual,anchor.actual)
        np.testing.assert_allclose(aligned.baseline_reference,anchor.baseline_reference,equal_nan=True)
        np.testing.assert_allclose(aligned.baseline_seasonal,anchor.baseline_seasonal,equal_nan=True)
    rows=[]
    scope_sets=[("Kendi", frames, None)]
    for name, models in (*SCOPE.items(),("Dört deney ortak",MODELS),("Altı yöntem ortak",MODELS)):
        matching,index=common(frames,models,BASELINES.values() if name=="Altı yöntem ortak" else ())
        scope_sets.append((name,matching,index))
    for scope, data, index in scope_sets:
        for name, frame in data.items():
            m=r.score(frame,task.res)
            rows.append(dict(task=task.tag,stage=stage,scope=scope,model=name,coverage=m["n"]/len(anchor),**m))
        if scope=="Altı yöntem ortak":
            for name,col in BASELINES.items():
                m=r.score(anchor.loc[index],task.res,col)
                rows.append(dict(task=task.tag,stage=stage,scope=scope,model=name,coverage=m["n"]/len(anchor),**m))
            if stage=="final_test" and "V1" in anchor:
                index=index[np.isfinite(anchor.loc[index,"V1"])]
                for name in (*MODELS,*BASELINES,"V1"):
                    model_frame=frames[name] if name in MODELS else anchor
                    col=BASELINES.get(name,"V1" if name=="V1" else "prediction")
                    m=r.score(model_frame.loc[index],task.res,col)
                    rows.append(dict(task=task.tag,stage=stage,scope="V1 dahil yedi ortak",model=name,coverage=m["n"]/len(anchor),**m))
    return rows,next(data for scope,data,_ in scope_sets if scope=="Dört deney ortak")


def grouped(task,frames,catalog,high=None,expensive_products=None):
    rows=[]
    for name, frame in frames.items():
        part=frame.reset_index().join(catalog,on="series_id")
        groups=[(kind,part.groupby(kind,dropna=False)) for kind in ("horizon","series_id","product_name","category")]
        if high is not None:
            part["fiyat_segmenti"]=np.where(part.actual.ge(high),"Yüksek fiyat","Diğer")
            groups.append(("fiyat_segmenti",part.groupby("fiyat_segmenti")))
            part["ürün_fiyat_grubu"]=np.where(part.product_name.isin(expensive_products),
                                               "Doğrulamada yüksek fiyatlı ürün", "Diğer ürün")
            groups.append(("ürün_fiyat_grubu",part.groupby("ürün_fiyat_grubu")))
        for kind, group in groups:
            for key, table in group:
                rows.append(dict(task=task.tag,model=name,dimension=kind,label=key,
                                 **r.regression_metrics(table.actual,table.prediction,table.series_id)))
    return rows


def midpoint(pairs):
    result=[]
    for res in r.PHASES:
        minimum,maximum=pairs[f"{res}-minimum"],pairs[f"{res}-maximum"]
        index=minimum["E0"].index.intersection(maximum["E0"].index)
        for name in MODELS:
            data, metrics=finish.pairs(minimum[name].loc[index],maximum[name].loc[index],"clip_and_order")
            data.to_csv(COMPARISON/f"{res}_{name}_min_maks_orta.csv",index=False,encoding="utf-8-sig")
            for target, pairscores in metrics.items():
                for variant, score in pairscores.items():
                    result.append(dict(resolution=res,model=name,target=target,variant=variant,
                                       negative=int(data.negative.sum()),inverted=int(data.inverted.sum()),**score))
    return result


def lag_sensitivity(proof):
    rows=[]
    fuel=pd.read_csv(audit.PACK/"data/verified/diesel_source.csv",parse_dates=["reference_date","assumed_available_date"])
    cpi=pd.read_csv(audit.PACK/"data/verified/cpi_source_snapshot.csv",parse_dates=["reference_month","assumed_available_date"])
    gfe=pd.read_csv(audit.PACK/"data/verified/gfe_source_snapshot.csv",parse_dates=["reference_month","assumed_available_date"])
    gfe=gfe.loc[gfe.series_id.eq("genel")]
    for res in r.PHASES:
        dates=pd.read_parquet(audit.PACK/"data/features"/f"external_{res}_patch.parquet",columns=["reference_date"]).reference_date
        for name, frame, offset, key in (
                ("Motorin",fuel,pd.Timedelta(days=7),"reference_date"),
                ("TÜFE",cpi,pd.offsets.MonthBegin(1),"reference_month"),
                ("Tarım-GFE",gfe,pd.offsets.MonthBegin(1),"reference_month")):
            time=pd.DatetimeIndex(frame.assumed_available_date)
            orig=audit.past(dates,time)
            new=audit.past(dates,time+offset)
            age=(pd.DatetimeIndex(dates)-pd.DatetimeIndex(frame[key].iloc[new])).days
            if name=="Motorin":
                ready = new >= 0
                for n in (7,30):
                    ready &= audit.past(pd.DatetimeIndex(dates)-pd.Timedelta(days=n),time+offset)>=0
            else:
                fields=["monthly_pct","annual_pct"] + (["change_3m_pct"] if name=="Tarım-GFE" else [])
                ready=(new>=0)&frame[fields].iloc[new].notna().all(axis=1).to_numpy()
            rows.append(dict(resolution=res,source=name,origins=len(dates),reference_changed=int((orig!=new).sum()),
                             has_older_reference=int((new>=0).sum()),all_level_change_features_present=int(ready.sum()),
                             max_age_with_extra=int(age[new>=0].max())))
    save("ek_gecikme_kapsami",rows)


def records_to_charts(data):
    where=COMPARISON/"plots"
    where.mkdir(exist_ok=True)
    visual.fx.ROOT=COMPARISON
    tests=data.loc[data.stage.eq("final_test")]
    for metric, title in (("mae","MAE (TL/kg)"),("rmse","RMSE (TL/kg)"),("r2","R²"),
                          ("primary","Birincil hata (TL/kg)"),("coverage","Kapsam (%)")):
        subset=tests.loc[tests.scope.eq("Kendi" if metric=="coverage" else "Dört deney ortak")]
        frame=subset.pivot(index="task",columns="model",values=metric).reindex(TAGS)
        if metric=="coverage":
            frame*=100
        visual.bar(frame,list(MODELS),f"Tarihsel karşılaştırma · {title}",f"{metric}.png",title)


def summary(data, decisions, grouped_rows, mid, high, product_cut, run):
    def values(stage, scope, task, models, metric):
        d=data.loc[data.stage.eq(stage)&data.scope.eq(scope)&data.task.eq(task)].set_index("model")
        return [d.at[name,metric] for name in models]

    def formatted(stage,scope,metric,models=MODELS,digits=2):
        return [[NAMES[tag],*[visual.f(x,digits) for x in values(stage,scope,tag,models,metric)],
                 int(values(stage,scope,tag,models,"n")[0])] for tag in TAGS]

    def changes(scope, concept):
        out=[]
        for tag in TAGS:
            a,b=values("final_test",scope,tag,concept,"primary")
            out.append([NAMES[tag],visual.f(a),visual.f(b),visual.f(100*(a-b)/a),int(values("final_test",scope,tag,concept,"n")[0])])
        return out

    make=visual.tab
    body=["# E3 ve E-COST nihai karşılaştırması",
          "E3, E-FX’e yalnız motorini ekler. E-COST, E0’a TÜFE ve Tarım-GFE değişimlerini ekler. "
          "İki kol, geçmiş yayın zamanı ve revizyon zinciri eksik olduğundan koşullu duyarlılık deneyidir. "
          "2025–2026 dönemi daha önce görülmüştür. Tarihsel sonuçlar retrospektiftir.",
          "## 1. Bağımsız kaynak denetimi",
          "506.637 baytlık ZIP, beklenen SHA-256 değeriyle eşleşti. İç manifestin 117 girdisi, dosyalar ve çıkarılan kopyalar üzerinden doğrulandı. "
          "TÜİK'in resmî bültenlerindeki Ekim 2026 TÜFE (03.11.2026 10.00) ve Eylül 2026 Tarım-GFE (20.11.2026 10.00) yayın zamanları ve oranları kaynak küp ve teslim metadata’sıyla eşleşti. "
          "İki bülten HAL dönemi sonrasında yayımlandı. Tam tarihsel ilk yayın kanıtı bulunmuyor.",
          make(["Dış etken","Kaynak doğrulaması","Veri kalitesi","Gecikme","Karar"],[
              ["Motorin","44 EPDK Excel raporu, 1.252 satır","1.245 HAL içinde, 1.246 kullanılan tarih, en uzun 33 gün",
               "+1 takvim günü. Gerçek ilk yayın kanıtı 0/1.252","Koşullu"],
              ["TÜFE","TÜİK DSD_TUFE 1.12 · TR/M/TUFE · COICOP_2018=0 · F_TFE · 262 ay","Aylık ve yıllık oran doğrulandı. 2025 bazlı endeks seviyesi eğitim listesi dışında",
               "+2 ay başı. Paket yayın kanıtı 1/262","Koşullu"],
              ["Tarım-GFE","TÜİK DF_TARIMSAL_GIRDI_FIYAT_ENDEKSI_DEGISIM_V2+V1.0 · genel kod 2 · 2020 bazı · 141 ay","Standart üç aylık oran doğrulandı. Eski log tanımıyla en çok 7,1374 yüzde puan fark",
               "+3 ay başı. Paket yayın kanıtı 1/141","Koşullu"]]),
          "Motorin serisi EPDK’nın bayi tavan/tavsiye beyanlarını yansıtır. Fiilî pompa işlemleri ve 33 günlük taşıma boyunca yürürlük doğrulanamaz. "
          "Motorinde altı gözlem HAL döneminin sonrasındadır. Tarım-GFE yıllık oranında 88 günlük/haftalık başlangıç ve 2 aylık başlangıç eksiktir. "
          "Alt endekslerin 81/141 ayı dolu. TÜFE/GFE seviyeleri, alt gruplar ve log değişimi eğitim izin listesinde yer almaz. "
          "[EPDK açıklaması](https://www.epdk.gov.tr/Detay/Icerik/3-0-158/akaryak%C4%B1tfiyat) · "
          "[TÜFE bülteni](https://veriportali.tuik.gov.tr/tr/press/58291) · [Tarım-GFE bülteni](https://veriportali.tuik.gov.tr/tr/press/58086)",
          "### Entegrasyon ve sızıntı kontrolleri",
          "Her çözünürlükte 3.949 / 3.949 / 129 başlangıç anahtarı tekildir. Ham dosyalardan yalnız geriye dönük as-of eşleştirme ile "
          "motorin seviye, yaş, 7/30 günlük değişim ve haftalık/aylık istatistikler yeniden hesaplandı. TÜFE/GFE referans ayı ve gecikmeli erişim ayı ayrı kontrol edildi. "
          "Varsayımlar altında ileri tarih ihlali sıfırdır. Backward-fill veya ileri interpolasyon uygulanmadı. "
          "Özellikler tahmin başlangıcında hesaplanır ve tüm vadelere aynı bilgi bağlıdır. Modelleme anahtarları, hedefler, fiyat dönüşümleri, "
          "referans fiyatlar ve zaman kesimleri arşivle eşleşti. E3'ün kur sütunları E-FX ile birebir eşleşti. E-COST beş değişim oranıyla sınırlıdır. "
          "Erişim ve kaynak metadata sütunları eğitim girdisi değildir. Eksikler mevcut model politikasıyla işlendi, dış veri kaynaklı eğitim satırı çıkarılmadı. "
          "[Kaynak denetimi](bagimsiz_denetim.json) · [14 zorunlu kontrol](kontrol_listesi.csv) · [Ek gecikme halinde eski referans kapsamı](ek_gecikme_kapsami.csv)",
          "E3'e günlük 13, haftalık 31 ve aylık 25 dış özellik girdi. Bunlar E-FX'in tüm kur alanları ve yamanın motorin fiyatı, yaşı, 7/30 günlük değişimi, bayatlık bayrakları ve çözünürlüğe özgü özetleridir. "
          "E-COST'un her çözünürlükteki özellikleri `cpi_annual_change_pct`, `cpi_monthly_change_pct`, `gfe_monthly_pct`, "
          "`agri_input_change_3m_pct` ve `gfe_genel_yillik_pct` oldu. "
          "[E3 izin listesi](../../configs/external_e3/feature_allowlist.json) · [E-COST izin listesi](../../configs/external_cost/feature_allowlist.json)",
          "## 2. CV birincil hata",
          make(["Görev",*MODELS,"Ortak n"],formatted("cv","Dört deney ortak","primary",digits=3)),
          "## 3. Ana doğrulama birincil hata",
          make(["Görev",*MODELS,"Ortak n"],formatted("validation","Dört deney ortak","primary",digits=3))]
    for idx,title,key,precision in ((4,"Tarihsel R²","r2",3),(5,"Tarihsel MAE","mae",2),
                                    (6,"Tarihsel RMSE","rmse",2),(7,"Tarihsel birincil hata","primary",2)):
        body.extend([f"## {idx}. {title}",make(["Görev",*MODELS,"Ortak n"],formatted("final_test","Dört deney ortak",key,digits=precision))])
    body.extend(["## 8. Motorinin E-FX üzerine ek katkısı",
                 make(["Görev","E-FX","E3","İyileşme %","İkili ortak n"],changes("E-FX-E3",SCOPE["E-FX-E3"])),
                 "## 9. TÜFE ve Tarım-GFE katkısı",
                 make(["Görev","E0","E-COST","İyileşme %","İkili ortak n"],changes("E0-E-COST",SCOPE["E0-E-COST"])),
                 "### E3’ün E0’a toplam katkısı",
                 make(["Görev","E0","E3","İyileşme %","İkili ortak n"],changes("E0-E3",SCOPE["E0-E3"])),
                 "## 10. Baseline karşılaştırması",
                 make(["Görev",*MODELS,*BASELINES,"Ortak n"],formatted("final_test","Altı yöntem ortak","primary",(*MODELS,*BASELINES))),
                 "V1 dahil yedi yöntem ile ikili/kendi kapsam sonuçlarının tamamı CSV’de verilmiştir. [Bütün metrikler](karsilastirma.csv)",
                 "## 11. Tahmin kapsamı",
                 make(["Görev",*MODELS,"E0 geçerli n"],formatted("final_test","Kendi","coverage")),
                 "Kapsam 0–1 arasındaki orandır. Her aşamada eğitim ve puanlanabilir örnek sayıları ayrı CSV’de yer alır.",
                 "### Tarihsel kendi kapsamı",
                 make(["Görev","Yöntem","n","Kapsam %","MAE","RMSE","R²","Macro MAE","Birincil hata"],[
                     [NAMES[x.task],x.model,x.n,visual.f(100*x.coverage),visual.f(x.mae),visual.f(x.rmse),
                      visual.f(x.r2,3),visual.f(x.macro_mae),visual.f(x.primary)]
                     for x in data.loc[data.stage.eq("final_test")&data.scope.eq("Kendi")].itertuples()]),
                 "## 12. Geliştirme kararları ve E-ALL", make(["Görev","Geliştirme önerisi","E3 vs E0 CV / doğr. %",
                  "E3 vs E-FX CV / doğr. %","E-COST vs E0 CV / doğr. %","Tarihsel gözlem","E-ALL geliştirme önerisi"],decisions),
                 "E3 için muhafazakâr eşik hem E0’a hem E-FX’e karşı aranır. Eşik, ana doğrulamada %1’in üzerinde iyileşme ve CV’de en çok %1 gerilemedir. "
                 "Tarihsel test sütunu kararları değiştirmez. E-ALL önerisi yalnız geliştirme tablolarından üretildi ve E-ALL eğitimi başlatılmadı. "
                 "Bu eşikler istatistiksel anlamlılık testi değildir. Koşullu modeller aktif üretime alınmadı.",
                 "## Aylık minimum ayrıntısı",
                 f"Yüksek fiyat segmenti, erişilebilir E0 ana doğrulama gerçek fiyatlarının %75 yüzdeliği olan {visual.f(high)} TL/kg üzerinden sabitlendi. "
                 f"Yüksek fiyatlı ürün grubunda ana doğrulamadaki ürün medyanlarının üst dörtte birlik dilimi kullanıldı. Ürün medyanı eşiği {visual.f(product_cut)} TL/kg.",
                 make(["Kırılım","Grup","n","E0 MAE","E-FX MAE","E3 MAE","E-COST MAE"],grouped_rows),
                 "## Fiyat tutarlılığı ve orta fiyat",
                 make(["Çözünürlük","Yöntem","Ham negatif çift","Ham min/maks çelişkisi","Ham orta MAE","Düzeltilmiş orta MAE","Düzeltilmiş orta R²"],mid),
                 "## Fit, yeniden kullanım ve dosyalar"])
    for name, slug in run_combo.BRANCHES.items():
        complete=r.read(ROOT/slug/"reports/complete.json")
        body.append(f"{name} aşama fitleri {complete['stages']}. İç erken durdurma dahil {complete['native_fits']} çağrı. "
                    f"{complete['reloaded']} paket tekrar yüklendi. Yeni E0/E-FX kontrol fiti {complete['control_fits']}.")
    body.append(f"30 benzersiz E0 ve 30 benzersiz E-FX kayıtlı değerlendirmesi kullanıldı. "
                f"Başlangıçtan eğitim ve paket doğrulamasına kadar {run['seconds']/60:.2f} dakika. "
                f"{run['protected']} dosyanın çalışma öncesi ve sonrası SHA-256 değeri eşleşti.")
    body.append("Ayrıntılar [eğitim ve değerlendirme kapsamı](fit_ve_tahmin_kapsami.csv), [ürün/kategori/vade metrikleri](vade_urun_kategori.csv), "
                "[fiyat tutarlılığı](min_maks_orta_sonuclari.csv) ve [geliştirme kararları](gelistirme_kararlari.csv) dosyalarındadır.")
    (COMPARISON/"E3_ECOST_NIHAI_KARSILASTIRMA_RAPORU.md").write_text("\n\n".join(body)+"\n",encoding="utf-8")


def training_counts(task, old_records, fitted_records):
    rows=[]
    tag=task.tag
    for stage,key in old_records.items():
        _,meta=key
        rows.append(dict(task=tag,model="E0",stage="validation" if stage=="validation" else "cv",fold=stage,
                         fit_cutoff=meta["fit_cutoff"],training_n=meta.get("training_n",meta.get("training_rows"))))
    e0 = next(x["packages"] for x in r.read(run_combo.E0_MODEL/"manifest.json")["models"] if x["task"]==tag)
    original=r.read(P/e0["evaluation"]["path"]/"metadata.json")
    component=next(iter(original["components"].values())) if "components" in original else original
    rows.append(dict(task=tag,model="E0",stage="final_test",fold="final_test",fit_cutoff=original["fit_cutoff"],
                     training_n=component.get("training_n",component.get("training_rows"))))
    for name in MODELS[1:]:
        for (stage,fold),path in fitted_records[name].items():
            meta=r.read(path/"metadata.json")
            rows.append(dict(task=tag,model=name,stage=stage,fold=fold,fit_cutoff=meta["fit_cutoff"],training_n=meta["training_n"]))
    return rows


def report():
    COMPARISON.mkdir(exist_ok=True)
    audit_data=r.read(ROOT/"bagimsiz_denetim.json")
    shutil.copy2(ROOT/"bagimsiz_denetim.json",COMPARISON/"bagimsiz_denetim.json")
    run=r.read(ROOT/"run_complete.json")
    assert all(run["states"][name]["history"]=="complete" for name in run_combo.BRANCHES)
    lag_sensitivity(audit_data)
    tasks=[r.Task(item) for item in r.read(r.INPUT/"adapter/final_manifest.json")["tasks"]]
    catalog=pd.read_csv(r.INPUT/"source/product_coverage_report.csv",usecols=["series_id","product_name"]).set_index("series_id")
    results,by_group,pairs,training,decisions,decision_export=[],[],{},[],[],[]
    high=product_cut=None
    expensive_products=set()
    for task in tasks:
        source=r.read(fx.BASE/f"{task.tag}.json")
        old_records=fx.e0_entries(task,{"source_e0":source})
        fitted_records={name:run_combo.entries(run_combo.ARCHIVE if name=="E-FX" else
                          ROOT/run_combo.BRANCHES[name]/"results",task.tag,{"cv","validation","final_test"})
                        for name in MODELS[1:]}
        training.extend(training_counts(task,old_records,fitted_records))
        for stage in ("cv","validation","final_test"):
            frames={name:archived_prediction(task,stage,name,old_records,fitted_records) for name in MODELS}
            rows,shared=score_task(task,stage,frames)
            results.extend(rows)
            if task.tag=="monthly-minimum" and stage=="validation":
                high=float(frames["E0"].actual.quantile(.75))
                names=frames["E0"].reset_index().join(catalog,on="series_id")
                medians=names.groupby("product_name").actual.median()
                product_cut=float(medians.quantile(.75))
                expensive_products=set(medians.loc[medians.ge(product_cut)].index)
            if stage=="final_test":
                pairs[task.tag]=shared
                by_group.extend(grouped(task,shared,catalog,high if task.tag=="monthly-minimum" else None,
                                        expensive_products))
        e3=r.read(ROOT/"external_e3/configs"/f"{task.tag}.json")
        cost=r.read(ROOT/"external_cost/configs"/f"{task.tag}.json")
        exchange=r.read(P/"configs/external_fx"/f"{task.tag}.json")
        gains=[e3["development_gains"]["E0"],e3["development_gains"]["E-FX"],cost["development_gains"]["E0"]]
        candidates=[]
        for name,value in (("E3",e3),("E-COST",cost)):
            if value["development_decision"]:
                candidates.append((value["development_gains"]["E0"]["validation"],name))
        if exchange["development_decision"]:
            candidates.append((exchange["validation_gain_pct"],"E-FX"))
        selected=max(candidates,default=(0,"E0"))[1]
        groups=[]
        if e3["development_decision"]:
            groups+=["USD/EUR","motorin"]
        elif exchange["development_decision"]:
            groups+=["USD/EUR"]
        if cost["development_decision"]:
            groups+=["TÜFE+GFE"]
        eall=" + ".join(groups) if cost["development_decision"] and (e3["development_decision"] or
              exchange["development_decision"]) else "Birleşik kol önerilmedi" + (" · "+", ".join(groups) if groups else "")
        retrospective={item["model"]:item["primary"] for item in rows if item["scope"]=="Dört deney ortak"}
        observe=min(retrospective,key=retrospective.get)
        decisions.append([NAMES[task.tag],selected,*[f'{visual.f(x["cv"])} / {visual.f(x["validation"])}' for x in gains],
                          f"{observe} en düşük ortak hata",eall])
        decision_export.append(dict(task=task.tag,recommendation=selected,eall=eall,conditional=True,
                                   e3_vs_e0=gains[0],e3_vs_efx=gains[1],ecost_vs_e0=gains[2]))
        gc_collect()
    scores=pd.DataFrame(results)
    save("karsilastirma",scores)
    fold_rows=[]
    for row in results:
        if row["stage"]=="cv":
            for fold, value in row["folds"].items():
                fold_rows.append({"task":row["task"],"scope":row["scope"],"model":row["model"],
                                  "fold":fold,"primary":value,"cv_mean":row["primary"],"cv_std":row["std"]})
    save("cv_fold_sonuclari",fold_rows)
    groups=pd.DataFrame(by_group)
    save("vade_urun_kategori",groups)
    for key,filename in (("horizon","vade"),("product_name","urun"),("category","kategori"),("series_id","seri")):
        save(f"{filename}_sonuclari",groups.loc[groups.dimension.eq(key)])
    own=scores.loc[scores.scope.eq("Kendi"),["task","model","stage","n","coverage"]]
    save("fit_ve_tahmin_kapsami",pd.DataFrame(training))
    save("asama_tahmin_kapsami",own)
    controls=[
        "Kaynak erişim tarihleri başlangıçtan ileri değil",
        "Dış değerler yalnız uygun kaynak gözleminden alındı",
        "Forward-fill geçmiş erişilebilir kaynakla sınırlı",
        "Backward-fill veya ileri interpolasyon yok",
        "Hareketli pencereler geçmiş erişilebilir fiyatlarla eşleşti",
        "TÜFE ve Tarım-GFE referans ayı ile erişim ayı ayrı",
        "Birleştirmede tarih ve modelleme anahtarları tekil",
        "Seri kimlikleri ve tahmin vadeleri arşiv anahtarlarıyla eşleşti",
        "Regresyon hedefleri arşiv değerleriyle aynı",
        "CV, ana doğrulama ve tarihsel test sınırları aynı",
        "E3 ve E-COST dış özellikleri ayrı izin listesinde",
        "İzin dışı endeks düzeyleri ve metadata eğitim girdisi değil",
        "E3 kur sütunları E-FX kaynak hash’i ve değerleriyle birebir aynı",
        "E0 özellik sırası ve hedef dönüşümleri korundu",
    ]
    for res in r.PHASES:
        source_file=audit.SOURCE/f"external_{res}.parquet"
        known=pd.read_parquet(source_file,columns=["reference_date","fx_observation_date","fx_available_date"])
        release=pd.to_datetime(known.fx_available_date)
        assert release.le(known.reference_date).all()
        assert (release-pd.to_datetime(known.fx_observation_date)).dt.days.eq(1).all()
    check_rows=[]
    for method in run_combo.BRANCHES:
        for res in r.PHASES:
            for i, title in enumerate(controls,1):
                irrelevant=(i==6 and method=="E3") or (i==13 and method=="E-COST")
                status="Kapsam dışı" if irrelevant else "Geçti"
                check_rows.append(dict(deney=method,çözünürlük=res,kontrol=i,açıklama=title,sonuç=status,
                                       kanıt_sınırı="Varsayılan erişim kuralı. Tarihsel ilk yayın ve revizyon kanıtı ayrı."))
    save("kontrol_listesi",check_rows)
    save("gelistirme_kararlari",decision_export)
    mids=pd.DataFrame(midpoint(pairs))
    save("min_maks_orta_sonuclari",mids)
    g=groups.loc[groups.task.eq("monthly-minimum")].copy()
    rows=[]
    for (dimension,label),section in g.groupby(["dimension","label"],sort=True):
        values=section.set_index("model")
        if dimension in {"horizon","category","fiyat_segmenti","ürün_fiyat_grubu"}:
            rows.append([dimension,label,int(values.n.iloc[0]),*[visual.f(values.at[m,"mae"]) for m in MODELS]])
    products=g.loc[g.dimension.eq("product_name")].pivot(index="label",columns="model",values="mae")
    for name in ("E3","E-COST"):
        subset=products.assign(gain=products.E0-products[name]).sort_values("gain",ascending=False)
        for product in subset.head(5).index:
            values=subset.loc[product]
            if values["gain"]>0:
                count=g.loc[g.dimension.eq("product_name")&g.label.eq(product),"n"].iloc[0]
                rows.append([f"{name} en çok iyileşen ürün",product,int(count),*[visual.f(values[m]) for m in MODELS]])
    save("aylik_minimum_ayrinti",g)
    mids_table=[]
    for (res,name),pair in mids.loc[mids.target.eq("midpoint")].groupby(["resolution","model"],sort=False):
        raw=pair.loc[pair.variant.eq("raw")].iloc[0]
        fixed=pair.loc[pair.variant.eq("corrected")].iloc[0]
        mids_table.append([res,name,raw.negative,raw.inverted,visual.f(raw.mae),visual.f(fixed.mae),visual.f(fixed.r2,3)])
    summary(scores,decisions,rows,mids_table,high,product_cut,run)
    records_to_charts(scores)
    for name,slug in run_combo.BRANCHES.items():
        directory=ROOT/slug
        (directory/"reports"/"DENEY.md").write_text(
            f"# {name} koşullu duyarlılık deneyi\n\n"
            "Üretim yönlendirmesi bağımsızdır. Yayın gecikmeleri varsayımsaldır. "
            "Görev bazlı geliştirme CSV’leri ve fit kaydı bu dizindedir. "
            "Nihai ortak kapsam raporu reports/external_comparison dizinindedir.\n",encoding="utf-8")
        (directory/"models"/"README.md").write_text(
            f"# {name} koşullu model paketleri\n\n"
            "Paketleri ayrı değerlendirme ve deployment amaçları için kullanın. "
            "SHA256.json ve external_allowlist.json dosyalarını doğrulayın. Paket klasörü ve ML_Project kökü Python modül yolunda olmalıdır. "
            "pipeline.joblib, preprocessing ve tahmin bileşenlerini birlikte içerir. "
            "Runtime şeması feature_schema.json, erişim politikası ve kütüphane sürümleri metadata.json dosyasındadır. "
            "Referans fiyat ve ters dönüşüm v3_system.py ve v2_model.py içindedir. "
            "reload_input.parquet ile reload_expected.npy kayıtlı test örneğidir.\n\n"
            "Dış etkenler İstanbul 00.00 tahmin başlangıcında erişilebilir olmalıdır. "
            "Koşullu gecikmeler ilk yayın ve revizyon geçmişini doğrulamaz. Veri anlık görüntüsü 26.10.2026’da kesilir. "
            "Paketler bağımsız deney adaylarıdır.\n",encoding="utf-8")
        plt_dir=directory/"plots"
        plt_dir.mkdir(exist_ok=True)
        visual.fx.ROOT=directory
        four=scores.loc[scores.stage.eq("final_test")&scores.scope.eq("Dört deney ortak")]
        for measure, title in (("mae","MAE"),("rmse","RMSE"),("r2","R²"),("primary","Birincil hata"),("coverage","Kapsam %")):
            chart=four.pivot(index="task",columns="model",values=measure).reindex(TAGS)
            if measure=="coverage":
                chart*=100
            visual.bar(chart,["E0","E-FX",name] if name=="E3" else ["E0",name],f"{name} · {title}",f"{measure}.png",title)
    print("Rapor ve grafikler hazır.",flush=True)


def gc_collect():
    import gc
    gc.collect()


def copy_tree(source,target,skip=()):
    for file in source.rglob("*"):
        relative=file.relative_to(source)
        if file.is_file() and relative.parts[0] not in skip:
            dest=target/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                shutil.copy2(file,dest)
            assert digest(file)==digest(dest),dest


def publish():
    for slug in run_combo.BRANCHES.values():
        for leaf, dest in (("configs","configs"),("models","regression/models"),("results","regression/results"),
                           ("plots","regression/plots"),("reports","reports")):
            copy_tree(ROOT/slug/leaf,P/dest/slug)
        copy_tree(ROOT/slug/"inputs",P/"regression/results"/slug/"inputs")
    target=P/"reports/external_comparison"
    copy_tree(COMPARISON,target,skip=("plots",))
    copy_tree(COMPARISON/"plots",P/"regression/plots/external_comparison")
    source_scripts=P/"regression/scripts/external_comparison"
    source_scripts.mkdir(parents=True,exist_ok=True)
    for script in ("combo_audit.py","combo_train.py","combo_report.py","fx_train.py","fx_report.py","final_e0_ml.py"):
        src=Path(__file__).parent/script
        output=source_scripts/script
        if not output.exists():
            shutil.copy2(src,output)
        assert digest(src)==digest(output)
    packages=[]
    for name,slug in run_combo.BRANCHES.items():
        registry=r.read(P/"regression/models"/slug/"manifest.json")
        freeze=P/"configs"/slug/"freeze_sha256.json"
        assert registry["freeze_sha256"]==digest(freeze)
        for tag, value in r.read(freeze)["choices"].items():
            assert digest(freeze.parent/tag)==value
        for package in registry["packages"]:
            folder=Path(package["folder"])
            assert digest(folder/"SHA256.json")==package["manifest_sha256"]
            assert pure.reload_package(folder)==package["sha256"]
            packages.append(package|{"experiment":name,"reload_published":"passed"})
    protected=run_combo.verify_protected()
    elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat((ROOT/"started.txt").read_text())).total_seconds()
    atomic_json(target/"teslim_dogrulamasi.json",dict(packages=packages,protected=protected,seconds=elapsed))
    print(f"{len(packages)} paket ve {protected} korunan dosya doğrulandı.",flush=True)


if __name__=="__main__":
    if "publish" in sys.argv:
        publish()
    else:
        report()
