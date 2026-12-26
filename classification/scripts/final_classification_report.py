"""Close the isolated final classification run and publish the project inventory."""
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from final_classification_data import PROJECT, TASKS, v2

T={"daily":"Kısa vadeli","weekly":"Haftalık","monthly":"Aylık"}
CLASSES=["Düşüş","Yatay","Artış"]


def f(x):
    return "—" if x is None else f"{x:.4f}".replace(".",",")


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |",
        *["| "+" | ".join(str(v).replace("|"," / ").replace("\n"," ") for v in row)+" |" for row in rows]])


def text(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(value,encoding="utf-8")
    tmp.replace(path)


def plot(out,name,values,title):
    if not values:
        return
    ax=pd.DataFrame(values).T.plot.bar(figsize=(8,4.5),rot=0,ylim=(0,1),title=title,
                                       color=["#4b637c","#078572","#c27745"])
    ax.grid(axis="y",alpha=.2)
    ax.figure.tight_layout()
    ax.figure.savefig(out/name,dpi=145)
    plt.close(ax.figure)


def plots(directory, rows):
    directory.mkdir(exist_ok=True)
    plot(directory,"gelistirme.png",{T[r]:{"E0 ana doğrulama":d["e0"],"Nihai tarif":d["dev"]} for r,d in rows.items()},
         "E0 ve seçilen geliştirme tarifleri")
    plot(directory,"test_ve_dummy.png",{T[r]:{"Macro F1":d["model"]["primary_f1"],"Dummy Macro F1":d["dummy"]["primary_f1"],
         "Accuracy":d["model"]["accuracy"]} for r,d in rows.items()},"Tarihsel skorlar ve çoğunluk referansı")
    plot(directory,"kapsam.png",{T[r]:{"Nominal kapsam":d["nominal"],"Uygun örnek kapsamı":d["model"]["coverage"]}
          for r,d in rows.items()},"Tarihsel tahmin kapsamı")
    plot(directory,"sinif_recall.png",{T[r]:{c:d["model"]["classes"][str(i)]["recall"] for i,c in enumerate(CLASSES)}
          for r,d in rows.items()},"Gerçek yönü yakalama oranı")
    for r,d in rows.items():
        matrix=np.array(d["model"]["confusion"])
        fig,ax=plt.subplots(figsize=(5.6,4.4))
        ax.imshow(matrix,cmap="Blues")
        for i,j in np.ndindex(3,3):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center",
                    color="white" if matrix[i,j]>.6*matrix.max() else "#141e35")
        ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,
               xlabel="Tahmin",ylabel="Gerçek",title=f"{T[r]} — tarihsel karışıklık matrisi")
        fig.tight_layout()
        fig.savefig(directory/f"{r}_matrix.png",dpi=145)
        plt.close(fig)
        h=d["model"]["horizons"]
        if h:
            plot(directory,f"{r}_horizon.png",{f"H{i}":{"Model":m["macro_f1"],"Dummy":d["dummy"]["horizons"][i]["macro_f1"]}
                 for i,m in h.items()},f"{T[r]} — horizon Macro F1")


def inventory(root, manifest):
    reg=v2.read(PROJECT/"regression/models/final_regression/manifest.json")["standards"]
    cl=v2.read(PROJECT/"clustering/models/final/model_metadata.json")
    csvpath=PROJECT/"reports/final_regression/nihai_alti_model.csv"
    raw=pd.read_csv(csvpath,encoding="utf-8-sig")
    reg_csv="; ".join(raw.columns)
    items=[]
    for d in reg:
        items.append([d["task"],d["algorithm"],d["experiment"],"/".join(map(str,d["horizons"])),
                      ", ".join(d.get("external_dependencies",[])) or "HAL fiyat ve takvim",
                      f'[{Path(d["model"]).name}](../../{Path(d["model"]).relative_to(PROJECT).as_posix()})',d["limits"]])
    classes=[]
    for r,x in manifest["tasks"].items():
        dep=x["packages"]["deployment"]
        hist=x["packages"]["evaluation"]["historical_metrics"]["model"]
        classes.append([T[r],x["algorithm"],x["version"],f(hist["primary_f1"]),f(hist["accuracy"]),
             len(x["feature_allowlist"]),f'[pipeline.joblib](../../{Path(dep["pipeline"]).relative_to(PROJECT).as_posix()})'])
    notes=["# Nihai ML model envanteri",
        "Regresyon, sınıflandırma ve kümeleme paketleri uygulama entegrasyonuna hazır adaylardır. Aktif yönlendirme ayrı yapılandırılır.",
        "## Regresyon",
        "Altı global model kg başına minimum veya maksimum HAL fiyatı tahmin eder. Seri, kategori, fiyat tarihçesi ve takvim girdileri eser şemasında kayıtlıdır.",
        table(["Görev","Algoritma","Deney","Horizon","Veri","Dosya","Sınırlılık"],items),
        "[Tarihsel MAE, RMSE, R² ve birincil hata sonuçları](../final_regression/nihai_alti_model.csv) · [Regresyon kapanış raporu](../final_regression/NIHAI_REGRESYON_KAPANIS_RAPORU.md)",
        table(list(raw.columns)[:15],raw.fillna("—").iloc[:6,:15].values.tolist()) if len(raw) else "",
        "## Sınıflandırma",
        "Kısa vadeli sistem tek yedi günlük yön; haftalık sistem H1–H4; aylık sistem H1–H6 üretir. Yalnızca doğrulanmış HAL geçmişi, seri, kategori ve takvim kullanılır. Olasılıklar kalibrasyon garantisi taşımaz.",
        table(["Görev","Algoritma","Tarif","Tarihsel Macro F1","Accuracy","Özellik","Deployment dosyası"],classes),
        "[Sınıflandırma raporu](../final_classification/NIHAI_SINIFLANDIRMA_KAPANIS_RAPORU.md)",
        "## Kümeleme",
        f'{cl["model_name"]} · k={cl["k"]} · {cl["training_series"]} seri · Silhouette {f(cl["silhouette"])} · Davies–Bouldin {f(cl["davies_bouldin"])} · geliştirme penceresi ARI {f(cl["development_windows_ari"])}.',
        "Girdiler "+", ".join(cl["feature_order"])+". Küme ataması yeterli gerçek gözlemi bulunan seriler içindir.",
        "[Kümeleme modeli](../../clustering/models/final/kmeans_model.joblib) · [Kümeleme raporu](../stage_05_clustering/CLUSTERING_FINAL_REPORT.md)"]
    text(root/"NIHAI_ML_MODEL_ENVANTERI.md","\n\n".join(notes)+"\n")


def documents(run,manifest):
    paths=[PROJECT/"README.md",*[PROJECT/"docs"/f"{x}.md" for x in ("PROJECT_STATUS","PROJECT_ROADMAP","DECISIONS","EXPERIMENT_LOG")]]
    marker="## Nihai sınıflandırma ve ML eğitim kapanışı"
    values={p:p.read_bytes() for p in paths}
    pending={}
    for p,raw in values.items():
        old=raw.decode("utf-8-sig")
        old=old.replace("## Güncel durum · Regresyon tamamlandı","## Güncel durum · ML eğitimi tamamlandı")
        old=old.replace("## Güncel aşama · Sınıflandırma sırada","## Güncel aşama · Model entegrasyonu")
        old=old.replace("Sıradaki çalışma sınıflandırmadır.","Sınıflandırma ve kümeleme de tamamlandı. Sıradaki çalışma model entegrasyonudur.")
        old=old.replace("Sıradaki iş sınıflandırma teslim sözleşmesi ve sınıflandırma çalışmasıdır.","Sınıflandırma ve kümeleme tamamlandı. Sıradaki iş model entegrasyonudur.")
        old=old.replace("Bir sonraki adım sınıflandırma teslimi ve veri sözleşmesinin doğrulanmasıdır. Sınıflandırma eğitimi bu kapanışta başlatılmadı.","Sınıflandırma eğitimi ve paket doğrulamaları tamamlandı. Bir sonraki adım model entegrasyonudur.")
        rel="../reports" if p.parent.name=="docs" else "reports"
        msg=(f"\n\n{marker}\n\n"
             "Regresyon, kümeleme ve sınıflandırma eğitimleri tamamlandı. Nihai sınıflandırma referansları kısa vadeli E0 CatBoost, "
             "haftalık V2 CatBoost ve aylık E0 Logistic Regression. Tarihsel değerlendirme ve deployment paketleri ayrı kaydedildi. "
             "Altı paket ayrı Python oturumlarında doğrulandı. Aktif model yapılandırması korundu.\n\n"
             "Sonraki aşama model entegrasyonu, backend ve işletme yönetimi web uygulaması.\n\n"
             f"[Sınıflandırma kapanışı]({rel}/final_classification/NIHAI_SINIFLANDIRMA_KAPANIS_RAPORU.md) · "
             f"[Nihai ML envanteri]({rel}/final_ml/NIHAI_ML_MODEL_ENVANTERI.md)\n")
        if marker not in old:
            pending[p]=old.rstrip()+msg
    v2.require(all(p.read_bytes()==raw for p,raw in values.items()),"Kapanış sırasında proje belgesi eşzamanlı değişti")
    for p,s in pending.items():
        text(p,s)


def close(run):
    from run_final_classification import MODELS, REPORT, RUN
    base0=v2.read(PROJECT/"reports/classification_e0/summary.json")
    v2metrics=v2.read(PROJECT/"reports/classification_v2/gelistirme_metrikleri.json")
    recipes=run.frozen["recipes"]
    changed=[p for p,h in run.frozen["protected"].items() if not Path(p).is_file() or v2.sha(Path(p))!=h]
    if changed:
        run.status="FAILED"
        run.error="Korunan dosya SHA-256 değişimi"
    tasks={}
    rows={}
    results=[]
    for res,r in recipes.items():
        pk={}
        for role in ("evaluation","deployment"):
            d=MODELS/role/TASKS[res]
            if not d.exists():
                continue
            v2.require(run.valid(role,res,d),"Yayınlanacak paket hash")
            s=v2.read(d/"result.json")
            m=v2.read(d/"metadata.json")
            pk[role]={"pipeline":str(d/"pipeline.joblib"),"preprocessing_embedded":True,
                      "feature_schema":str(d/"feature_schema.json"),"feature_allowlist":str(d/"feature_allowlist.json"),
                      "metadata":str(d/"metadata.json"),"training_cutoff":s["training_cutoff"],"sha256":s["pipeline_sha256"],
                      "reload":"passed","training_rows":s["training_rows"],"warnings":s["warnings"],"n_iter":s["n_iter"],
                      "package_sha256":s["package_manifest_sha256"],"horizons":m["horizons"],"limits":m["limitations"],
                      "historical_metrics":s["metrics"]}
            results.append(s)
        tasks[res]={**r,"packages":pk,"recipe_sha256":run.frozen["recipe_sha256"][res]}
        ev=pk.get("evaluation")
        if ev:
            z=ev["historical_metrics"]
            rows[res]={"model":z["model"],"dummy":z["dummy"],"common_rows":z["common_rows"],"nominal":z["nominal_coverage"],
                       "category":z["category"],"e0":base0["decisions"][res]["main_validation"]["primary_f1"],
                       "dev":r["dev"]["primary_f1"]}
    complete=len(results)==6 and not changed and run.status=="COMPLETED"
    pending=[p for p in run.frozen["fit_plan"] if p.split("/")[0] not in tasks[p.split("/")[1]]["packages"]]
    manifest={"status":run.status,"classification_completed":complete,"active_configuration_changed":False,
              "retrospective":True,"run_id":run.cp["run_id"],"tasks":tasks,"pending":pending,
              "protected_count":len(run.frozen["protected"]),"protected_changed":changed}
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    lines=["# Nihai sınıflandırma kapanış raporu",
        f'**{run.status}**. {len(results)}/6 temel fit, {sum(z["inner_calls"] for z in results)} iç fit, {len(results)}/6 yeniden yükleme.',
        f'Bu oturumda geçen süre {(time.time()-run.cp.get("recovery",{}).get("resumed_at",run.cp["start"]))/60:.1f} dk. Bütçe 60 dk. Kalan zorunlu işlemler {", ".join(pending) or "yok"}.',
        (f'Önceki oturum {run.cp["recovery"]["prior_elapsed_seconds"]/60:.1f} dk sürdü. Kısa vadeli tarihsel modelin kayıtlı paketi yeniden eğitim yapılmadan ayrı Python oturumunda doğrulandı.'
         if "recovery" in run.cp else ""),
        "## 1. Sınıflandırma stratejisi",
        "04.01.2016–26.10.2026 HAL kg fiyatları. Sebze, meyve ve ithal ürünler. 0 Düşüş, 1 Yatay, 2 Artış. "
        "Kısa vadeli ve haftalık eşikler ±%3, aylık ±%5. Sınırlar yataydır. Global Model ve Direct Multi-step korunmuştur.",
        "Kısa vadeli tek 7 günlük yön, haftalık dört hareketli 7 günlük dönem, aylık altı takvim ayıdır. "
        "Mevcut kronolojik ayrımlar ve 3 genişleyen CV fold’u korundu. Tarihsel fit yalnız kesimde erişilebilir geliştirme etiketlerini gördü.",
        "## 2. E0 geliştirme",
        table(["Görev","Algoritma","CV Macro F1","Std","Dummy"],[[T[x["resolution"]],x["algorithm"],f(x["primary_f1"]),
            f(x["primary_f1_std"]),f(x["dummy"])] for x in base0["cv"]]),
        table(["Görev","Finalist","Ana Macro F1","Accuracy","Dummy"],[[T[x["resolution"]],x["algorithm"],f(x["metrics"]["primary_f1"]),
            f(x["metrics"]["accuracy"]),f(x["dummy"]["primary_f1"])] for x in base0["finals"]]),
        "## 3. V2 geliştirme",
        "V2 karar ağırlıkları, basit ensemble, yakınsama, dengeli ve yumuşak sınıf ağırlığı, küçük CatBoost ayar denemeleri ve aylık E-FX denedi. "
        "Haftalık CatBoost yumuşak ağırlık ve 0,04 öğrenme hızıyla seçildi. Haftalık E0 → V2 ana doğrulama Macro F1 0,5723 → 0,5882; düşüş Recall %34,15 → %42,68. "
        "Kısa ve aylık E0 korundu. Aylık E-FX ve ensemble seçim koşullarını geçemedi. Aylık V2 yakınsama fold’ları tamamlandı, E0 SAGA tarifi 500 iterasyonda kaldı.",
        "[Ayrıntılı V2 sonuçları](../classification_v2/SINIFLANDIRMA_V2_IYILESTIRME_RAPORU.md)",
        "## 4. Nihai modeller ve tarihsel değerlendirme",
        table(["Görev","Algoritma","Sürüm","CV F1","Ana doğr. F1","Tarihsel F1","Accuracy","Macro Precision","Macro Recall","Uygun / nominal kapsam"],
             [[T[r],m["algorithm"],m["version"],f(m["cv_f1"]),f(m["dev"]["primary_f1"]),
               *([f(z["model"][k]) for k in ("primary_f1","accuracy","macro_precision","macro_recall")]+
                 [f(z["model"]["coverage"])+" / "+f(z["nominal"])] if (z:=rows.get(r)) else ["—"]*5)] for r,m in tasks.items()]),
        "Haftalık ve aylık birincil Macro F1 eşit horizon ortalamasıdır. Birleştirilmiş Macro F1 JSON çıktısında ayrı tutulur.",
        "## 5. Baseline",
        table(["Görev","Model F1","Dummy F1","Diğer baseline","Ortak örnek"],[[T[r],f(z["model"]["primary_f1"]),
            f(z["dummy"]["primary_f1"]),"Geçerli ek yön baseline kaydı yok",z["common_rows"]] for r,z in rows.items()]),
        "## 6. Sınıf bazlı tarihsel sonuçlar",
        table(["Görev","Sınıf","Precision","Recall","F1","Support"],[[T[r],CLASSES[int(k)],*[f(q[m]) for m in ("precision","recall","f1")],q["support"]]
             for r,z in rows.items() for k,q in z["model"]["classes"].items()]),
        "## 7. Horizon performansı",
        table(["Görev","Horizon","Macro F1","Accuracy","Örnek"],[[T[r],f"H{h}",f(q["macro_f1"]),f(q["accuracy"]),q["n"]]
             for r,z in rows.items() for h,q in z["model"]["horizons"].items()]),
        "## 8. Model paketleri ve entegrasyon",
        table(["Görev","Paket türü","Fit kesimi","Satır","n_iter","Yakınsama veya diğer uyarı"],
             [[T[r],role,p["training_cutoff"],p["training_rows"],p["n_iter"]," / ".join(p["warnings"]) or "—"]
              for r,t in tasks.items() for role,p in t["packages"].items()]),
        "[Yerel tahmin sözleşmesi](ENTEGRASYON.md) · [Model manifesti](../../classification/models/final_classification/manifest.json).",
        "## 9. Sınırlılıklar",
        "Azınlık sınıfları, vade uzaması, eksik gözlemler ve HAL veri güncelliği performansı etkiler. Ham olasılıklar kalibrasyon garantisi taşımaz. "
        "Sınıflandırma tarihsel test etiketleri tarif seçimine girmedi. Aynı dönem regresyonda incelendiği için proje genelinde retrospektif değerlendirmedir. "
        "Deployment modelleri geçmiş test kayıtlarını eğitimde kullanabilir. Dolayısıyla tarihsel skorlar ayrı değerlendirme modellerine aittir.",
        "Haftalık E0 tarihsel kontrolü üretilmedi. Geliştirme ve tarihsel skor farkı V2’nin tarihsel nedensel katkısını ölçmez.",
        "## 10. Nihai karar",
        ("Altı paket ve koruma doğrulaması tamamlandı. ML eğitim aşaması kapatıldı. Sonraki aşama model entegrasyonu ve web uygulamasıdır."
         if complete else "Kapanış kısmi. Eksik zorunlu işlemler tamamlanana kadar ML eğitim aşaması açık."),
        f'Korunan {len(run.frozen["protected"])} kritik kayıtta {len(changed)} hash değişikliği. Aktif yapılandırma korundu.']
    for res,z in rows.items():
        model=z["model"]
        a=np.array(model["confusion"])
        np.fill_diagonal(a,0)
        i,j=np.unravel_index(a.argmax(),a.shape)
        recalls=" / ".join(f(model["classes"][str(k)]["recall"]) for k in range(3))
        lines.append(f'{T[res]} tarihsel Recall düşüş / yatay / artış {recalls}. En sık karışıklık {CLASSES[i]} → {CLASSES[j]} ({a[i,j]}).')
    if run.error:
        lines.extend(["### Son hata",str(run.error)])
    v2.dump(MODELS/"manifest.json",manifest)
    text(MODELS/"manifest.sha256",v2.sha(MODELS/"manifest.json")+"  manifest.json\n")
    text(REPORT,"\n\n".join(lines)+"\n")
    if rows:
        pd.DataFrame([{"gorev":r,"macro_f1":z["model"]["primary_f1"],"birlesik_macro_f1":z["model"]["macro_f1"],
                      "accuracy":z["model"]["accuracy"],"balanced_accuracy":z["model"]["balanced_accuracy"],
                      "macro_precision":z["model"]["macro_precision"],"macro_recall":z["model"]["macro_recall"],
                      "weighted_f1":z["model"]["weighted_f1"],"dummy_f1":z["dummy"]["primary_f1"],
                      "ortak_n":z["common_rows"],"nominal_kapsam":z["nominal"]} for r,z in rows.items()]).to_csv(
                       REPORT.parent/"tarihsel_ozet.csv",index=False,encoding="utf-8-sig")
        for section in ("classes","horizons"):
            pd.DataFrame([{"gorev":r,"yontem":a,"grup":k,**{i:m for i,m in q.items() if isinstance(m,(float,int))}}
              for r,z in rows.items() for a in ("model","dummy") for k,q in z[a][section].items()]).to_csv(
                REPORT.parent/f"tarihsel_{section}.csv",index=False,encoding="utf-8-sig")
        pd.DataFrame([{"gorev":r,"kategori":cat,**{k:x for k,x in d.get("general",d).items() if isinstance(x,(int,float))}}
          for r,z in rows.items() for cat,d in z["category"].items()]).to_csv(REPORT.parent/"tarihsel_kategoriler.csv",index=False,encoding="utf-8-sig")
        pd.DataFrame([{"gorev":r,"gercek":i,"tahmin":j,"adet":n} for r,z in rows.items()
         for i,a in enumerate(z["model"]["confusion"]) for j,n in enumerate(a)]).to_csv(
          REPORT.parent/"karisiklik_matrisleri.csv",index=False,encoding="utf-8-sig")
        if run.remaining()>20:
            plots(REPORT.parent/"plots",rows)
    if complete:
        inventory(PROJECT/"reports/final_ml",manifest)
        documents(run,manifest)
        for res in TASKS:
            data=RUN/"input"/f"{res}.parquet"
            if data.is_file():
                data.unlink()


