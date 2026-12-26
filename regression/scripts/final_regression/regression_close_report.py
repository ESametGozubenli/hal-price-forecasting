"""Close regression with exact archived forecasts, registry references, and documentation."""
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import combo_report as prior
import combo_train as combo
import final_e0_ml as pure
import finish
import fx_report as graphs
import fx_train as fx
import regression_close_train as last
import run as r
from common.training.artifacts import digest
from common.training.checkpoints import atomic_json

P, ROOT, TAG = last.P,last.ROOT,last.TAG
FINAL = ROOT/"final_regression"
REPORT = FINAL/"reports"
PLOT = FINAL/"plots"
REGISTRY = FINAL/"models"
FXREG = P/"regression/models/external_fx/manifest.json"
E0REG = P/"regression/models/final_e0_ml/manifest.json"
ORDER = graphs.TAGS
NAME = graphs.NAME
METHODS = ("E0","E-FX","E3","E-COST","E-ALL")
BASELINE = {"Naive":"baseline_reference","Seasonal Naive":"baseline_seasonal"}
COLS = ("primary","mae","rmse","r2","macro_mae")


def save(name, data):
    pd.DataFrame(data).to_csv(REPORT/f"{name}.csv",index=False,encoding="utf-8-sig")


def metric_row(result,fields):
    return [graphs.f(result[key],3 if key in {"r2","std"} else 2) for key in fields]


def direct_archive(tag, model):
    ref={"E0":fx.E0_REPORT,"E-FX":combo.FX_REPORT,
         **{method:P/"reports"/slug for method,slug in combo.BRANCHES.items() if method!="E-ALL"},
         "E-ALL":ROOT/"external_all/reports"}[model]
    return r.rowset(pd.read_csv(ref/f"{tag}_tarihsel_tahminler.csv",dtype={"series_id":"string"}))


def align(anchor, by_name):
    index=anchor.index
    for name, frame in by_name.items():
        assert len(frame)==len(anchor) and anchor.index.difference(frame.index).empty,name
        np.testing.assert_allclose(frame.reindex(anchor.index).actual,anchor.actual)
        index=index.intersection(frame.index[np.isfinite(frame.prediction)],sort=False)
    assert len(index)
    return index


def head_metrics(task,stage,scope,models,index=None,denominator=None):
    rows=[]
    for name, frame in models.items():
        data=frame if index is None else frame.loc[index]
        metric=r.score(data,task.res,BASELINE.get(name,"V1" if name=="V1" else "prediction"))
        rows.append(dict(task=task.tag,stage=stage,scope=scope,model=name,
                         coverage=metric["n"]/(denominator if denominator is not None else len(frame)),**metric))
    return rows


def compare_all(task,catalog):
    source=r.read(fx.BASE/f"{TAG}.json")
    e0=fx.e0_entries(task,{"source_e0":source})
    recorded={name:combo.entries(last.old_root(name),TAG,{"cv","validation"})
              for name in ("E-FX","E3","E-COST")}
    recorded["E-ALL"]=combo.entries(ROOT/"external_all/results",TAG,{"cv","validation"})
    rows,segments=[],[]
    for stage,cutoff in (("cv",task.development),("validation",task.selection),("final_test",None)):
        if stage=="final_test":
            models={name:direct_archive(TAG,name) for name in METHODS}
        else:
            old=[path for fold,(path,_) in e0.items() if (fold=="validation")==(stage=="validation")]
            models={"E0":r.rowset(pd.concat([pd.read_csv(file,dtype={"series_id":"string"}) for file in old]),cutoff)}
            for name, entries in recorded.items():
                models[name]=combo.preds([path for (phase,_),path in entries.items() if phase==stage],cutoff)
        anchor=models["E0"]
        index=align(anchor,models)
        rows.extend(head_metrics(task,stage,"kendi",models))
        rows.extend(head_metrics(task,stage,"beş ML ortak",models,index,len(anchor)))
        for ref in ("E0","E-FX","E3","E-COST"):
            pair={ref:models[ref],"E-ALL":models["E-ALL"]}
            shared=align(anchor,pair)
            rows.extend(head_metrics(task,stage,f"{ref}/E-ALL ortak",pair,shared,len(anchor)))
        idx=index[np.isfinite(anchor.loc[index,list(BASELINE.values())]).all(axis=1)]
        rows.extend(head_metrics(task,stage,"baseline ortak",models|dict.fromkeys(BASELINE,anchor),idx,len(anchor)))
        if stage=="final_test":
            mask=np.isfinite(anchor.loc[idx,"V1"])
            rows.extend(head_metrics(task,stage,"V1 dahil ortak",models|dict.fromkeys(BASELINE,anchor)|{"V1":anchor},idx[mask],len(anchor)))
            segments.extend(prior.grouped(task,{name:f.loc[index] for name,f in models.items()},catalog))
    save("e_all_karsilastirma",rows)
    save("e_all_vade_urun_kategori",segments)
    return pd.DataFrame(rows)


def package_path(pack):
    return Path(pack["folder"]) if "folder" in pack else P/pack["path"]


def verify_package(pack,conditional):
    directory=package_path(pack)
    sha= pure.reload_package(directory)
    assert sha==pack["sha256"],directory
    manifest_hash=digest(directory/"SHA256.json")
    if "manifest_sha256" in pack:
        assert manifest_hash==pack["manifest_sha256"]
    metadata=r.read(directory/"metadata.json")
    assert bool(metadata.get("conditional_historical_availability",False))==conditional
    return directory,sha,manifest_hash,metadata


def standard_and_research():
    originals={a["task"]:a for a in r.read(E0REG)["models"]}
    existing={a["task"]:a for a in r.read(FXREG)["packages"] if a["purpose"]=="deployment"}
    standards={}
    for tag in ORDER:
        policy=P/"configs/external_fx"/f"{tag}.json"
        audit=r.read(policy)
        gate=r.read(policy.parent/"freeze_sha256.json")
        assert digest(policy)==gate["choices"][policy.name]
        choose_fx=audit["validation_gain_pct"]>1 and audit["cv_gain_pct"]>=-1
        assert bool(audit["development_decision"])==choose_fx and choose_fx==(tag in existing)
        pack=existing[tag] if choose_fx else originals[tag]["packages"]["deployment"]
        folder,sha,manifest,meta=verify_package(pack,False)
        e0_cfg=fx.BASE/f"{tag}.json"
        assert digest(e0_cfg)==originals[tag]["selection_sha256"]
        e0=r.read(e0_cfg)
        candidate=audit["candidate"] if choose_fx else originals[tag]["candidate"]
        features=(P/"configs/external_fx/feature_allowlist.json" if choose_fx else e0_cfg)
        schema=folder/"feature_schema.json"
        assert schema.is_file()
        # External packages carry the fitted model and raw runtime schema in the registry.
        standards[tag]={"task":tag,"candidate":candidate,"model_version":meta.get("model_version",candidate),
                        "model_representation":e0["specs"][e0["candidate"]]["representation"],
                        "algorithm":e0["specs"][e0["candidate"]]["algorithm"],"experiment":"E-FX" if choose_fx else "E0",
                        "package_directory":str(folder),"model":str(folder/"pipeline.joblib"),"sha256":sha,
                        "package_sha256_manifest":manifest,"preprocessing":"pipeline.joblib içindeki eğitilmiş preprocessing",
                        "feature_schema":str(schema),"feature_schema_sha256":digest(schema),
                        "feature_allowlist":str(features),"feature_allowlist_sha256":digest(features),
                        "horizons":list(range(1,r.MAX_H[tag.split("-")[0]]+1)),"data_version":meta.get("data_version","burak-17.1"),
                        "fit_cutoff":meta["fit_cutoff"],"hal_observed_until":"2026-10-26","development_selection_hash":digest(policy),
                        "external_dependencies":["TCMB USD döviz satış","TCMB EUR döviz satış"] if choose_fx else [],
                        "accessibility":"Europe/Istanbul 00.00, +1 takvim günü" if choose_fx else "HAL kronolojik geçmişi",
                        "limits":"Kur doğrulaması 35 örnek bültenle desteklendi. Güncel tahmin için güncel HAL kapsamı gerekir." if choose_fx else
                                 "Güncel tahmin için güncel HAL kapsamı gerekir.","active":False,"reloaded":"passed"}
    assert {x for x in standards if standards[x]["experiment"]=="E-FX"}=={"daily-maximum","monthly-minimum","monthly-maximum"}
    research=[]
    for scope,slug in (("E3","external_e3"),("E-COST","external_cost"),("E-ALL","external_all")):
        root=ROOT/"external_all/models" if scope=="E-ALL" else P/"regression/models"/slug
        cfg=ROOT/"external_all/configs" if scope=="E-ALL" else P/"configs"/slug
        registry=r.read(root/"manifest.json")
        assert registry["freeze_sha256"]==digest(cfg/"freeze_sha256.json")
        gate=r.read(cfg/"freeze_sha256.json")
        for pack in registry["packages"]:
            if pack["purpose"]!="deployment":
                continue
            filename=f'{pack["task"]}.json'
            assert digest(cfg/filename)==gate["choices"][filename]
            assert r.read(cfg/filename)["development_decision"]
            current=pack
            if scope=="E-ALL":
                current=pack|{"folder":str(root/"deployment"/TAG)}
            _,sha,manifest,_=verify_package(current,True)
            research.append(dict(task=pack["task"],experiment=scope,conditional=True,
                                 package_directory=pack["folder"],sha256=sha,manifest_sha256=manifest,
                                 limits="İlk yayın ve revizyon geçmişi eksik. Yalnız koşullu duyarlılık adayı.",
                                 active=False,reloaded="passed"))
    output={"state":"regression_complete","next_stage":"classification","active_routing_changed":False,
            "standards":[standards[tag] for tag in ORDER],"conditional_research":research}
    atomic_json(REGISTRY/"manifest.json",output)
    return standards,research


def selected_analysis(tasks,standards,catalog):
    dev=pd.read_csv(P/"reports/external_comparison/karsilastirma.csv")
    summary, baselines, horizon, mid, scoped=[],[],[],[],[]
    pieces={}
    for tag in ORDER:
        task=tasks[tag]
        model=standards[tag]["experiment"]
        chosen=direct_archive(tag,model)
        old=direct_archive(tag,"E0")
        denominator=len(old)
        train=dev.loc[dev.task.eq(tag)&dev.model.eq(model)&dev.scope.eq("Kendi")].set_index("stage")
        scores=r.score(chosen,task.res)
        summary.append(dict(task=tag,algorithm=standards[tag]["algorithm"],experiment=model,
                            cv=train.at["cv","primary"],cv_std=train.at["cv","std"],
                            validation=train.at["validation","primary"],coverage=scores["n"]/denominator,**scores))
        anchor=old.reindex(chosen.index)
        np.testing.assert_allclose(anchor.actual,chosen.actual)
        chosen=chosen.assign(V1=anchor.V1)
        mask=np.isfinite(chosen[["actual","prediction",*BASELINE.values(),"V1"]]).all(axis=1)
        baselines.extend(head_metrics(task,"final_test","dört yöntem ortak",
                    {"Nihai saf ML":chosen,**dict.fromkeys(BASELINE,chosen),"V1":chosen},chosen.index[mask],denominator))
        ml_match=align(old,{"Nihai":chosen})
        scoped.extend(head_metrics(task,"final_test","seçili/E0 ortak",{"E0":old,"Nihai saf ML":chosen},ml_match,denominator))
        valid=chosen.loc[np.isfinite(chosen.prediction)]
        horizon.extend(prior.grouped(task,{model:valid},catalog))
        pieces[tag]=chosen
    for resolution in r.PHASES:
        min_tag,max_tag=(f"{resolution}-{side}" for side in ("minimum","maximum"))
        a,b=pieces[min_tag],pieces[max_tag]
        n_base=len(a.index.intersection(b.index))
        data, scores=finish.pairs(a,b,"clip_and_order")
        data.to_csv(REPORT/f"{resolution}_min_max_orta.csv",index=False,encoding="utf-8-sig")
        pair=f"{standards[min_tag]['experiment']} min + {standards[max_tag]['experiment']} maks"
        for name, stats in scores.items():
            for correction, result in stats.items():
                mid.append(dict(resolution=resolution,pair=pair,model=name,stage=correction,
                                negative_pairs=int(data.negative.sum()),inverted_pairs=int(data.inverted.sum()),
                                coverage=len(data)/n_base,**result))
    save("nihai_alti_model",summary)
    save("nihai_baseline_ortak",baselines)
    save("nihai_vade_urun_kategori",horizon)
    save("nihai_min_max_orta",mid)
    save("nihai_e0_ikili_ortak",scoped)
    return map(pd.DataFrame,(summary,baselines,horizon,mid,scoped))


def chart(summary,base,horizon,mixed,eall):
    graphs.fx.ROOT=FINAL
    index=summary.set_index("task").reindex(ORDER)
    pair=mixed.pivot(index="task",columns="model").reindex(ORDER)
    for key,title,unit in (("mae","Tarihsel MAE","TL/kg"),("rmse","Tarihsel RMSE","TL/kg"),("r2","Tarihsel R²","R²")):
        graphs.bar(pair[key],["E0","Nihai saf ML"],f"{title} · E0 ile ortak örnekler",f"{key}.png",unit)
    comparable=pd.read_csv(P/"reports/external_comparison/karsilastirma.csv")
    stage_rows=[]
    for tag in ORDER:
        part=comparable.loc[comparable.task.eq(tag)&comparable.scope.eq("Dört deney ortak")&
                            comparable.model.eq(index.at[tag,"experiment"])].set_index("stage")
        stage_rows.append(dict(task=tag,CV=part.at["cv","primary"],Doğrulama=part.at["validation","primary"],
                               Tarihsel=part.at["final_test","primary"]))
    frame=pd.DataFrame(stage_rows).set_index("task")
    graphs.bar(frame,["CV","Doğrulama","Tarihsel"],"Aşamaya özgü birincil hata · Her aşamanın kendi dönemi","asamalar.png","TL/kg")
    test=comparable.loc[comparable.stage.eq("final_test")&comparable.scope.eq("Dört deney ortak")].pivot(
        index="task",columns="model",values="primary").reindex(ORDER)
    for model in ("E-FX","E3","E-COST"):
        test[model]=100*(test.E0-test[model])/test.E0
    graphs.bar(test,["E-FX","E3","E-COST"],"Tarihsel dış etken katkısı · Dört model ortak","dis_etken.png","E0’a göre iyileşme (%)")
    means=base.pivot(index="task",columns="model",values="primary").reindex(ORDER)
    graphs.bar(means,["Nihai saf ML","Naive","Seasonal Naive","V1"],"Tarihsel baseline · Dört yöntem ortak","baseline.png","Birincil hata (TL/kg)")
    cover=index[["coverage"]].rename(columns={"coverage":"Kapsam"})*100
    graphs.bar(cover,["Kapsam"],"Nihai modellerin tahmin kapsamı","kapsam.png","Kapsam (%)")
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,res in zip(axes,r.PHASES):
        for tag in [t for t in ORDER if t.startswith(res)]:
            data=horizon.loc[horizon.task.eq(tag)&horizon.dimension.eq("horizon")].copy()
            h=data.label.astype(int)
            ax.plot(h,data.mae,marker="o",label=NAME[tag])
            ax.set_xticks(range(1,r.MAX_H[res]+1))
        ax.set_xlabel("Vade")
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("MAE (TL/kg)")
    fig.tight_layout()
    fig.savefig(PLOT/"vade.png",dpi=150)
    plt.close(fig)
    all_data=eall.loc[eall.scope.eq("beş ML ortak")].pivot(index="stage",columns="model",values="primary").reindex(["cv","validation","final_test"])
    all_data.index=["CV","Ana doğrulama","Tarihsel test"]
    graphs.bar(all_data,list(METHODS),"Aylık minimum birincil hata · Beş model ortak","aylik_minimum_e_all.png","TL/kg")


def write_report(summary,base,horizon,mid,eall,research,status):
    f=graphs.f
    table=graphs.tab
    decision=r.read(ROOT/"external_all/configs"/f"{TAG}.json")
    intervals=pd.read_csv(P/"reports/regression_v3/intervals.csv")
    monthly_mid=intervals.loc[intervals.target.eq("midpoint"),"coverage"]
    history=pd.read_csv(P/"reports/external_comparison/karsilastirma.csv")
    impact=[]
    for tag in ORDER:
        series=history.loc[history.task.eq(tag)&history.stage.eq("final_test")&history.scope.eq("Dört deney ortak")].set_index("model")
        a,b,c,d=(series.at[n,"primary"] for n in ("E0","E-FX","E3","E-COST"))
        impact.append([NAME[tag],f(100*(a-b)/a),f(100*(b-c)/b),f(100*(a-d)/a)])
    total=eall.loc[eall.scope.eq("beş ML ortak")].pivot(index="model",columns="stage",values=[*COLS,"std"])
    entries=[]
    for name in METHODS:
        values=total.loc[name]
        entries.append([name,f(values[("primary","cv")],3),f(values[("std","cv")],3),
                        f(values[("primary","validation")],3),f(values[("mae","final_test")]),
                        f(values[("rmse","final_test")]),f(values[("r2","final_test")],4),f(values[("primary","final_test")],3)])
    for stage in ("cv","validation","final_test"):
        assert eall.loc[eall.scope.eq("beş ML ortak")&eall.stage.eq(stage),"n"].nunique()==1
    n_scope=" / ".join(str(int(eall.loc[eall.scope.eq("beş ML ortak")&eall.stage.eq(stage),"n"].iloc[0]))
                       for stage in ("cv","validation","final_test"))
    refrows=[[name,f(val["cv_gain_pct"]),f(val["validation_gain_pct"]),"Geçti" if val["meets"] else "Geçmedi"]
             for name,val in decision["development_gains"].items()]
    rows=[[NAME[row.task],row.algorithm,row.experiment,f(row.cv,3),f(row.validation,3),f(row.mae),f(row.rmse),
           f(row.r2,3),f(row.primary),"%"+f(100*row.coverage)] for row in summary.itertuples()]
    bands=[]
    for task, group in base.groupby("task",sort=False):
        get=group.set_index("model")
        bands.append([NAME[task],*[f(get.at[n,"primary"],3) for n in ("Nihai saf ML","Naive","Seasonal Naive","V1")],
                      get.n.iloc[0]])
    price=[[row.resolution,row.pair,row.model,row.stage,row.n,f(row.mae),f(row.rmse),f(row.r2,3),
            row.negative_pairs,row.inverted_pairs,"%"+f(row.coverage*100,1)] for row in mid.itertuples()]
    facts=[
        "# Nihai regresyon kapanış raporu",
        "Regresyon aşaması tamamlandı. Bu rapor ve nihai manifest, standart entegrasyon adaylarıyla koşullu araştırma adaylarının ayrı kayıtlarını içerir.",
        "## 1. Proje kapsamı",
        "04.01.2016–26.10.2026 HAL verisinde kilogram bazlı sebze, meyve ve ithal ürün serileri kullanıldı. "
        "Günlük H1–H7, hareketli haftalık H1–H4 ve tam takvim aylık H1–H6 için min ve maks TL/kg ayrı tahmin edilir. "
        "Global Model ürün serisi ve kategori bilgisini kullanır. Direct Multi-step her vadeyi aynı başlangıçta erişilebilir geçmişle tahmin eder. "
        "Orta fiyat iki tahminin aritmetik ortalamasıdır. Ön işleme her fitin kendi eğitim bölümünde öğrenildi. "
        "Üç genişleyen kronolojik CV fold’u, ayrı ana doğrulama ve 2025–2026 retrospektif test kullanıldı. "
        "Etiket, kaynak erişimi, tarih sınırı, vade ve anahtar kontrolleri arşiv bölümleriyle eşleştirildi.",
        "## 2. Tamamlanan deneyler",
        table(["Deney","Amaç ve yöntem","Sonuç ve sonraki aşamaya etkisi"],[
            ["V1","Linear Regression, XGBoost, LightGBM ve CatBoost temel karşılaştırması","Altı görev için başlangıç referansları ve baseline kıyası"],
            ["V2","Aylık log ve residual hedefleri, zaman ağırlığı ve Optuna","Aylık minimumda zaman ağırlıklı LightGBM, maksimumda CatBoost tariflerinin kaynağı"],
            ["V3","Ağırlık taraması, hedef dönüşümleri, ilave özellikler, Optuna ve yedekli sistemler","Günlük ve haftalık en iyi saf adayları ayırmak için geliştirme arşivi"],
            ["Saf E0","Altı saf ML tarifini tarihsel ve deployment paketlerine tamamlamak","Dış etken karşılaştırmasının sabit referansı"],
            ["E-FX","USD + EUR grubunu eklemek","Geliştirmede günlük maksimum ve iki aylık görev eşiği geçti"],
            ["E3","E-FX üzerine motorin","Aylık maksimum geliştirmede koşullu aday. Tarihsel ortak kapsamda E-FX daha düşük hata verdi"],
            ["E-COST","TÜFE ve Tarım-GFE değişimlerini eklemek","Aylık minimum koşullu aday. Tarihsel kazanım küçük"],
            ["E-ALL","Yalnız aylık minimumda E-FX ve E-COST gruplarını birleştirmek",
             "Geliştirme eşiği karşılandı" if decision["development_decision"] else "Değerlendirme paketi kaydedildi. Birleşim geliştirme eşiğini karşılamadı"]]),
        "[V1](../stage_07_09_regression/final/NIHAI_REGRESYON_RAPORU.md) · [V2](../monthly_v2/AYLIK_V2_SONUCLAR.md) · "
        "[V3](../regression_v3/V3_NIHAI_RAPORU.md) · [Saf E0](../final_e0_ml/NIHAI_E0_SAF_ML_RAPORU.md) · "
        "[E-FX](../external_fx/E_FX_NIHAI_RAPORU.md) · [E3 ve E-COST](../external_comparison/E3_ECOST_NIHAI_KARSILASTIRMA_RAPORU.md)",
        "## 3. E-ALL sonuçları",
        f"Beş ML modelinin ortak örnek sayısı CV, ana doğrulama ve tarihsel test sırasıyla **{n_scope}**. "
        "Birincil hata H1–H6 ürün serisi Macro MAE değerlerinin eşit ağırlıklı ortalamasıdır.",
        table(["Deney","CV birincil","CV σ","Ana doğr. birincil","Test MAE","Test RMSE","Test R²","Test birincil"],entries),
        table(["Referans","CV iyileşme %","Ana doğr. iyileşme %","Kural"],refrows),
        f"En güçlü uygun geliştirme referansı **{decision['best_reference']}**. Deployment kararı test öncesinde sabitlendi. "
        "Kural E0 ve en güçlü referansa karşı ayrı ayrı ana doğrulamada %1’in üzerinde iyileşme ve CV’de en çok %1 gerilemedir. "
        "129 başlangıçta 14 kur ve 5 maliyet sütunu birebir birleştirildi. İleri tarih ihlali ve dış özellikten ötürü satır kaybı sıfır. "
        "TCMB +1 gün, TÜFE +2 ay başı ve Tarım-GFE +3 ay başı sözleşmeleri kullanıldı. "
        "[E-ALL metrikleri, baseline ve V1](e_all_karsilastirma.csv) · [Vade/ürün/kategori](e_all_vade_urun_kategori.csv)",
        "## 4. Nihai altı saf ML modeli",
        "Aşağıdaki değerler seçilen her modelin kendi geçerli kapsamıdır. Seçim geliştirme verisi ve erişilebilirlik kanıtı üzerinden yapıldı.",
        table(["Görev","Algoritma","Deney","CV birincil","Ana doğr. birincil","Test MAE","Test RMSE","Test R²","Test birincil","Kapsam"],rows),
        "## 5. Tarihsel baseline karşılaştırması",
        "Dört yöntem aynı satırlarda puanlandı. Gösterilen değer birincil hatadır.",
        table(["Görev","Nihai saf ML","Naive","Seasonal Naive","V1 saf ML","Ortak n"],bands),
        "## 6. Dış etkenlerin katkısı",
        "Aşağıdaki iyileşmeler dört modelin ortak tarihsel örneklerindedir. USD/EUR ve TÜFE/Tarım-GFE grup olarak sınandı. "
        "Grup sonucu kişisel değişken katkısı veya nedensellik kanıtı değildir.",
        table(["Görev","USD+EUR vs E0 %","Motorin ilavesi vs E-FX %","TÜFE+GFE vs E0 %"],impact),
        "## 7. Koşullu araştırma adayları",
        table(["Görev","Deney","Paket","Sınırlılık"],[[NAME[v["task"]],v["experiment"],v["package_directory"],v["limits"]] for v in research]),
        "E-ALL değerlendirme paketi ayrı deney kayıtlarında saklanır. Temsilî doğrulama E-FX için 35 TCMB bültenine dayanır. "
        "Motorin, TÜFE ve Tarım-GFE ilk yayın veya revizyon dizileri eksiksiz değildir.",
        "## 8. Min/maks ve orta fiyat",
        "Her çözünürlükte iki seçili modelin ortak satırları kullanıldı. Ham tahminler ve mevcut negatif değer kırpma/sıralama düzeltmesi ayrı hesaplandı. "
        "Günlük, haftalık ve aylık çıktılar birbirine eşitlenmedi. Sayılar ham negatif çift ve ham min/maks çelişkisi sayılarıdır.",
        table(["Çözünürlük","Çift","Hedef","Çıktı","Ortak n","MAE","RMSE","R²","Negatif","Çelişki","Kapsam"],price),
        "## 9. Bilimsel sınırlılıklar",
        f"Aylık minimumun tarihsel R²’si yaklaşık 0,24. Bazı görevlerde Naive veya Seasonal Naive daha düşük birincil hata verir. "
        f"Aylık tahmin kapsamı %100’ün altındadır. Önceki V3 aylık orta fiyat aralıklarında %90 hedefe karşı "
        f"%{f(100*monthly_mid.min(),1)}–{f(100*monthly_mid.max(),1)} kapsama görüldü. "
        "Kapanış, bu aralıkları yeni modeller için yeniden kalibre etmez. 2025–2026 test dönemi önceki çalışmalarda görülmüştür. "
        "Sıfır mekanik zaman ihlali, ilk yayın veya revizyon güvencesi vermez.",
        "## 10. Uygulama entegrasyonu",
        "[Nihai model manifesti](../../regression/models/final_regression/manifest.json) altı standart modelin gerçek paketlerine hash doğrulamalı olarak işaret eder. "
        "[Yükleme ve giriş/çıkış sözleşmesi](ENTEGRASYON.md) model şemalarını açıklar. HAL geçmişi 26.10.2026 tarihinde kesiliyor. "
        "Güncel canlı tahmin için güncel ve yeterli HAL geçmişi ve gerekli dış veriler gerekir.",
        "## 11. Nihai karar",
        f"Regresyon aşaması kapatıldı. Yalnız aylık minimum E-ALL için {status['fits']} temel fit ve {status['native_fits']} gerçek fit çağrısı yapıldı. "
        f"İç erken durdurma çağrısı {status['native_fits']-status['fits']}, yeni kontrol fiti {status['e0_control_fits']}. "
        "On altı geliştirme kaydı ve dört tarihsel ML arşivi karşılaştırmada yeniden kullanıldı. "
        "Altı standart deployment paketi yeniden yüklendi ve kayıtlı örnekleriyle tahminleri eşleşti. "
        "Sınıflandırma sıradaki çalışma olarak kaydedildi. Regresyon için yeni iyileştirme deneyi planlanmadı.",
    ]
    (REPORT/"NIHAI_REGRESYON_KAPANIS_RAPORU.md").write_text("\n\n".join(facts)+"\n",encoding="utf-8")


def docs(standards,research,status):
    folder=ROOT/"doc_updates"
    original=last.protection()
    record=r.read(ROOT/"protected.json")["updated_docs_initial"]
    names=", ".join(f"{NAME[tag]} {standards[tag]['experiment']}" for tag in ORDER)
    updates={
        "README.md":("Regresyon teslimi","Regresyon aşaması ve altı standart saf ML adayının kaydı tamamlandı. Sıradaki çalışma sınıflandırmadır. "
                     "[Kapanış raporu](reports/final_regression/NIHAI_REGRESYON_KAPANIS_RAPORU.md) · "
                     "[Model manifesti](regression/models/final_regression/manifest.json)"),
        "docs/PROJECT_STATUS.md":("Güncel durum · Regresyon tamamlandı","V1, V2, V3, saf E0, E-FX, E3, E-COST ve son aylık minimum E-ALL çalışmaları kapatıldı. "
                     "Altı standart entegrasyon adayı ve koşullu araştırma kayıtları yayımlandı. Sıradaki iş sınıflandırma teslim sözleşmesi ve sınıflandırma çalışmasıdır. "
                     "[Kapanış raporu](../reports/final_regression/NIHAI_REGRESYON_KAPANIS_RAPORU.md)"),
        "docs/PROJECT_ROADMAP.md":("Güncel aşama · Sınıflandırma sırada","Regresyon deneyleri, model seçimi ve arşiv doğrulaması tamamlandı. "
                     "Bir sonraki adım sınıflandırma teslimi ve veri sözleşmesinin doğrulanmasıdır. Sınıflandırma eğitimi bu kapanışta başlatılmadı."),
        "docs/DECISIONS.md":("4 Aralık 2026 · Regresyon kapanış kararı",f"Standart liste {names}. Koşullu araştırma adayları ayrı tutulur. "
                            "Etkin yönlendirme değiştirilmedi. Seçimler geliştirme ve zaman erişimi kanıtına dayanır."),
        "docs/EXPERIMENT_LOG.md":("4 Aralık 2026 · Son E-ALL ve regresyon kapanışı",
                                 f"Aylık minimumda USD/EUR + TÜFE/Tarım-GFE ile {status['fits']} temel fit ve {status['native_fits']} gerçek çağrı yapıldı. "
                                 "Ayrı üç CV fold’u, ana doğrulama ve retrospektif test kullanıldı. "
                                 "[E-ALL ve nihai metrikler](../reports/final_regression/NIHAI_REGRESYON_KAPANIS_RAPORU.md)"),
    }
    changed={}
    for name,(heading,text) in updates.items():
        source=P/name
        dest=folder/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        assert digest(source)==record[name]
        before=source.read_bytes()
        newline=b"\r\n" if b"\r\n" in before else b"\n"
        addition=f"\n## {heading}\n\n{text}\n".encode().replace(b"\n",newline)
        if name in {"README.md","docs/PROJECT_STATUS.md","docs/PROJECT_ROADMAP.md"}:
            line=before.index(newline)+len(newline)
            after=before[:line]+addition+before[line:]
        else:
            after=before.rstrip(b"\r\n")+newline+addition
        dest.write_bytes(after)
        changed[name]={"before":record[name],"after":digest(dest)}
    atomic_json(REPORT/"dokuman_degisim_sha256.json",changed)
    assert last.protection()==original


def report():
    last.configure()
    for directory in (REPORT,PLOT,REGISTRY):
        directory.mkdir(exist_ok=True,parents=True)
    status=r.read(ROOT/"external_all/reports/complete.json")
    catalog=pd.read_csv(r.INPUT/"source/product_coverage_report.csv",usecols=["series_id","product_name"]).set_index("series_id")
    tasks={task.tag:task for task in map(r.Task,r.read(r.INPUT/"adapter/final_manifest.json")["tasks"])}
    chosen,research=standard_and_research()
    eall=compare_all(tasks[TAG],catalog)
    final,base,horizon,mid,scoped=selected_analysis(tasks,chosen,catalog)
    chart(final,base,horizon,scoped,eall)
    write_report(final,base,horizon,mid,eall,research,status)
    (REPORT/"ENTEGRASYON.md").write_text(
        "# Nihai regresyon entegrasyonu\n\n"
        "Manifestte model dosyası, paket ve özellik şeması hash’leri yer alır. Paket klasörünü ve ML_Project kökünü Python modül yoluna ekleyip pipeline.joblib dosyasını yükleyin. "
        "Wrapper içindeki preprocessing, hedef dönüşümü ve TL/kg ters dönüşümü birlikte kaydedilmiştir. Özellik sırasını ve runtime_inputs alanını feature_schema.json kaydından alın.\n\n"
        "Girdi her ürün serisi, kategori, tahmin başlangıcı ve horizon için ayrı satırdır. V3 ve E-FX wrapper’larında predict_at, sağlanan kaynak anlık görüntüsü tarihini ve desteklenen seriyi kontrol eder. "
        "Fiyat tahmini TL/kg cinsindedir. İz kaydı desteklenen model veya tahmin boşluğu durumunu verir. Eksik residual/log fiyat referanslarında NaN olabilir. "
        "E-FX girdileri yalnız başlangıçta erişilebilir TCMB gösterge döviz satış değerlerinden, +1 takvim günü kuralıyla oluşur. "
        "Aylık başlangıç, tamamlanmış önceki ayı ve takvim ayı başını gerektirir.\n\n"
        "Minimum, maksimum ve bunların ortalaması ayrı çıktılardır. Ham değerleri saklayın ve fiyat tutarlılığı düzeltmesini kayıtlı politikayla uygulayın. "
        "HAL kaynağı 26.10.2026’da biter. Daha yeni başlangıçlar için kaynağı güncelleyin ve mevcut veri kapsamını kontrol edin. "
        "Koşullu araştırma modellerinin erişim varsayımları standart yönlendirmeye alınmaz.\n",encoding="utf-8")
    docs(chosen,research,status)
    print("Nihai rapor, manifest, grafikler ve dokümanlar hazır.",flush=True)


def publish():
    last.configure()
    for leaf,dest in (("configs","configs"),("results","regression/results"),("models","regression/models"),("reports","reports")):
        prior.copy_tree(ROOT/"external_all"/leaf,P/dest/"external_all")
    prior.copy_tree(ROOT/"external_all/inputs",P/"regression/results/external_all/inputs")
    for leaf,dest in (("reports","reports"),("models","regression/models"),("plots","regression/plots")):
        prior.copy_tree(FINAL/leaf,P/dest/"final_regression")
    source_dir=P/"regression/scripts/final_regression"
    source_dir.mkdir(exist_ok=True,parents=True)
    for name in ("regression_close_train.py","regression_close_report.py","combo_train.py","combo_audit.py",
                 "combo_report.py","fx_report.py","fx_train.py","final_e0_ml.py"):
        src=Path(__file__).parent/name
        dest=source_dir/name
        if not dest.exists():
            shutil.copy2(src,dest)
        assert digest(src)==digest(dest)
    target=P/"reports/final_regression"
    registry=P/"regression/models/final_regression/manifest.json"
    standard=r.read(registry)
    checked=[]
    for entry in standard["standards"]:
        path=Path(entry["package_directory"])
        assert digest(path/"SHA256.json")==entry["package_sha256_manifest"]
        assert pure.reload_package(path)==entry["sha256"]
        checked.append(entry["task"])
    assert len(checked)==6
    new_registry=r.read(P/"regression/models/external_all/manifest.json")
    freeze=P/"configs/external_all/freeze_sha256.json"
    assert digest(freeze)==new_registry["freeze_sha256"]
    assert r.read(freeze)["choices"]=={f"{TAG}.json":digest(freeze.parent/f"{TAG}.json")}
    for pack in new_registry["packages"]:
        verify_package(pack,True)
    changes=r.read(target/"dokuman_degisim_sha256.json")
    # Confirm the user-authorized text updates before changing any live documentation.
    for name,verify in changes.items():
        assert digest(P/name) in {verify["before"],verify["after"]},name
        assert digest(ROOT/"doc_updates"/name)==verify["after"]
    for name,verify in changes.items():
        dest=P/name
        if digest(dest)==verify["before"]:
            tmp=dest.with_name(f".{dest.name}.regression-close.tmp")
            shutil.copy2(ROOT/"doc_updates"/name,tmp)
            tmp.replace(dest)
        assert digest(dest)==verify["after"]
    elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat((ROOT/"started.txt").read_text())).total_seconds()
    count=last.protection(check_docs=False)
    atomic_json(target/"teslim_dogrulamasi.json",{"standard_reloaded":checked,"e_all_reloaded":len(new_registry["packages"]),
                     "conditional_research":len(standard["conditional_research"]),"protected_files":count,"seconds":elapsed,
                     "registry_sha256":digest(registry),"updated_docs":changes,"active_routing_changed":False})
    print(f"{len(checked)} standart paket, {len(new_registry['packages'])} yeni E-ALL paketi ve {count} korunan dosya doğrulandı.",flush=True)


if __name__=="__main__":
    publish() if "publish" in sys.argv else report()
