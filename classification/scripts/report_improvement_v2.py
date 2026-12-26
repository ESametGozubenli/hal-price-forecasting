"""Build the V2 Turkish report, decision manifest and comparison figures."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS={"daily":"Kısa vadeli","weekly":"Haftalık","monthly":"Aylık"}
CLASSES=["Düşüş","Yatay","Artış"]


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(p,data):
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    t.replace(p)


def f(n):
    return "—" if n is None else format(n,".4f").replace(".",",")


def table(header, rows):
    return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join("---" for _ in header)+" |",
                      *["| "+" | ".join(str(x).replace("|"," / ").replace("\n"," ") for x in r)+" |" for r in rows]])


def select(methods,cfg):
    chosen={}
    cases={}
    for res in LABELS:
        base=methods.get(f"{res}/E0")
        if not base:
            continue
        baseline=base["validation"]
        acceptable=[]
        for m in methods.values():
            if m["resolution"]!=res or m["name"] in ("E0","Dummy","E0-finalist") or not m["validation"] or not m.get("retain"):
                continue
            v=m["validation"]
            cv_delta=m["cv_mean"]-base["cv_mean"]
            main_delta=v["primary_f1"]-baseline["primary_f1"]
            acc_loss=baseline["accuracy"]-v["accuracy"]
            loss=max(baseline["classes"][k]["recall"]-v["classes"][k]["recall"] for k in ("0","1","2"))
            recalls=[v["classes"][k]["recall"]-baseline["classes"][k]["recall"] for k in ("0","1","2")]
            ok=(cv_delta>=cfg["gain_min"]-1e-12 and main_delta>=cfg["gain_min"]-1e-12 and
                v["n"]==baseline["n"] and v["coverage"]>=baseline["coverage"] and loss<=cfg["max_single_recall_drop"])
            cases[f'{res}/{m["name"]}']={"qualified":ok,"cv_gain":cv_delta,"validation_gain":main_delta,
                                       "accuracy_loss":acc_loss,"accuracy_alert":acc_loss>cfg["accuracy_alert"],
                                       "recall_gains":recalls,"strong_practical_gain":main_delta>=cfg["strong_gain"]}
            if ok:
                acceptable.append(m)
        picked=base
        if acceptable:
            def priority(m):
                return 3 if m["name"]=="ensemble" else 2 if m.get("spec",{}).get("fx") else 1
            top=max(m["validation"]["primary_f1"] for m in acceptable)
            close=[m for m in acceptable if top-m["validation"]["primary_f1"]<cfg["gain_min"]]
            picked=min(close,key=lambda m:(priority(m),-m["validation"]["primary_f1"],m["cv_std"]))
        chosen[res]={**picked,"version":"E0" if picked["name"]=="E0" else "V2",
                     "reason":("Ortak kapsamda +0,005 CV ve ana doğrulama ile sınıf Recall koruma kuralı uygulanmıştır."
                              if picked["name"]!="E0" else
                              "Geliştirme eşiklerini birlikte geçen yeni tarif bulunmadı.")}
    return chosen,cases


def bar(path,title,values,limit=(0,1)):
    if not values:
        return
    ax=pd.DataFrame(values).T.plot.bar(figsize=(8.4,4.3),rot=0,title=title,ylim=limit,color=["#677c96","#087c71"])
    ax.grid(axis="y",alpha=.23)
    ax.set_axisbelow(True)
    ax.figure.tight_layout()
    ax.figure.savefig(path,dpi=140)
    plt.close(ax.figure)


def graphics(path,chosen,methods,attempts,deadline):
    path.mkdir(exist_ok=True)
    base=lambda res:methods[f"{res}/E0"]["validation"]
    bar(path/"macro_f1.png","Ana doğrulama birincil Macro F1",
        {LABELS[r]:{"E0":base(r)["primary_f1"],"Seçilen":m["validation"]["primary_f1"]} for r,m in chosen.items()})
    bar(path/"sinif_recall.png","Ana doğrulama sınıf bazlı Recall",
        {f'{LABELS[r]}\n{label}':{"E0":base(r)["classes"][str(i)]["recall"],
         "Seçilen":m["validation"]["classes"][str(i)]["recall"]}
         for r,m in chosen.items() for i,label in enumerate(CLASSES)})
    for r,m in chosen.items():
        if time.time()>deadline-20:
            break
        v=m["validation"]
        if v["horizons"]:
            bar(path/f"{r}_horizon.png",f"{LABELS[r]} horizon Macro F1",
                {f"H{i}":{"E0":base(r)["horizons"][i]["macro_f1"],"Seçilen":x["macro_f1"]}
                 for i,x in v["horizons"].items()})
        matrix=np.array(v["confusion"])
        fig,ax=plt.subplots(figsize=(5.4,4.2))
        ax.imshow(matrix,cmap="Blues")
        for i,j in np.ndindex(3,3):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center",
                    color="white" if matrix[i,j]>.57*matrix.max() else "#20252e")
        ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,
               xlabel="Tahmin",ylabel="Gerçek",title=f"{LABELS[r]} — seçilen aday")
        fig.tight_layout()
        fig.savefig(path/f"{r}_karisiklik.png",dpi=140)
        plt.close(fig)
    if attempts and time.time()<deadline-15:
        spent={}
        for row in attempts:
            key=row["spec"]["name"]
            spent[key]=spent.get(key,0)+row.get("seconds",0)/60
        fig,ax=plt.subplots(figsize=(8,4.6))
        ax.barh(list(spent),list(spent.values()),color="#087c71")
        ax.set(xlabel="Dakika",title="Deney başına eğitim maliyeti")
        fig.tight_layout()
        fig.savefig(path/"egitim_maliyeti.png",dpi=140)
        plt.close(fig)


def finish(state,cfg,run,report):
    report.parent.mkdir(parents=True,exist_ok=True)
    methods=state["methods"]
    chosen,checks=select(methods,cfg)
    attempts=[a for seq in state["attempts"].values() for a in seq]
    counts=Counter(a["status"] for a in attempts)
    elapsed=max(0,state["end_epoch"]-state["start_epoch"])
    preflight=read(run/"preflight.json") if (run/"preflight.json").is_file() else {}
    def timestamp(t):
        return datetime.fromtimestamp(t,timezone.utc).astimezone().isoformat(timespec="seconds")
    model_manifest=report.parent/"gelistirme_adaylari.json"
    frozen={}
    for res,m in chosen.items():
        packages=[]
        for obj in m["packages"]:
            p=Path(obj)
            targets=([p/"model.joblib",p/"preprocessing.joblib",p/"feature_schema.json"] if p.is_dir() else
                     [p,p.parent/"result.json"])
            packages.extend({"path":str(t),"sha256":digest(t)} for t in targets if t.is_file())
        frozen[res]={"version":m["version"],"recipe":m,"package_hashes":packages}
    write(model_manifest,{"status":state["terminal"],"run_id":state["run_id"],"active":False,
          "historical_test":False,"development_only":True,"candidates":frozen,"eligibility":checks})
    (report.parent/"gelistirme_adaylari.sha256").write_text(f"{digest(model_manifest)}  {model_manifest.name}\n",encoding="utf-8")
    write(report.parent/"gelistirme_metrikleri.json",{"methods":methods,"eligibility":checks,"skip":state["skipped"],
                                                     "attempts":attempts})
    def val(m,k):
        return f(m["validation"][k]) if m and m["validation"] else "—"
    def cv(m):
        return f(m["cv_mean"]) if m else "—"
    def named(res,n):
        return methods.get(f"{res}/{n}")
    def base(res):
        return named(res,"E0")
    def perf(m):
        z=m["validation"]
        return [LABELS[m["resolution"]],m["algorithm"],m["name"],f(m["cv_mean"]),f(m["cv_std"]),
                *[f(z[k]) if z else "—" for k in ("primary_f1","accuracy","balanced_accuracy","macro_precision","macro_recall","weighted_f1","coverage")]]
    rows=[perf(m) for m in methods.values()]
    section=[
      "# Sınıflandırma V2 geliştirme raporu",
      f'**{state["terminal"]}** · {state["run_id"]}',
      "Tarihsel test ve deployment fit sayısı sıfır. Adaylar yalnız geliştirme kapsamı içindir.",
      "## A. Çalışma ve bütçe",
      f'Başlangıç {timestamp(state["start_epoch"])}, bitiş {timestamp(state["end_epoch"])}. Geçen {elapsed/60:.1f} dk / 120 dk. '
      f'{counts["success"]} tamamlanan temel fit, {len(attempts)} denenen temel fit ve '
      f'{sum(a.get("inner_calls",0) for a in attempts)} iç erken durdurma çağrısı. '
      f'{counts["failed"]+counts["timed_out"]+counts["interrupted"]} başarısız, kesilmiş veya yarım fit.',
      f"Kontrol edilen korumalı kayıt sayısı {len(state['protected'])}, değişen {len(state.get('protected_changed',[]))}. "
      "Süre sınırı deney tamamlanmasını ve performans artışını garanti etmez.",
      table(["Görev","Deney","Fold","Durum","Tahmin sn","Gerçek sn","İç çağrı"],
            [[LABELS[a["spec"]["resolution"]],a["spec"]["name"],a["stage"],a["status"],a.get("estimated_seconds","—"),
              f(a.get("seconds")),a.get("inner_calls","—")] for a in attempts]),
      "## B. E0 ve V2 karşılaştırması",
      table(["Görev","Algoritma","Deney","CV Macro F1","CV std","Ana Macro F1","Accuracy",
             "Balanced Accuracy","Macro Precision","Macro Recall","Weighted F1","Kapsam"],rows),
      "## C. Karar optimizasyonu",
      "Yatay karar ağırlığı 1,0. Düşüş ve artış ağırlıkları yalnız CV’de seçildi. Karar ağırlıkları olasılık kalibrasyonu sağlamaz.",
      table(["Görev","E0 ana F1","Karar ana F1","Karar ağırlıkları 0/1/2","Accuracy değişimi","Önceki fold → sonraki fold F1"],
            [[LABELS[r],val(base(r),"primary_f1"),val(m,"primary_f1")," / ".join(f(x) for x in m["weights"]),
              f(m["validation"]["accuracy"]-base(r)["validation"]["accuracy"]),
              " / ".join(f(x["primary_f1"])+" (E0 "+f(x["default_f1"])+")" for x in m.get("walk_forward",[]))]
              for r in LABELS if (m:=named(r,"E0-karar"))]),
      "## D. Sınıf ağırlığı",
      "N / (3 × N_c) ilgili eğitim kesiminden hesaplandı. CatBoost iç erken durdurma ağırlıkları ayrıca iç eğitim kesiminden alındı. "
      "Sınıf ağırlığı, ham olasılıkların kalibrasyonunu değiştirebilir.",
      table(["Görev","E0 CV F1","Ağırlıklı CV F1","Ağırlıklı + karar CV F1","CV farkı","Ağırlıklı ana F1","Ağırlıklı + karar ana F1"],
            [[LABELS[r],cv(base(r)),cv(w),cv(d),f(w["cv_mean"]-base(r)["cv_mean"]) if w and base(r) else "—",
              val(w,"primary_f1"),val(d,"primary_f1")]
             for r in LABELS for w,d in [(named(r,"class-weight"),named(r,"class-weight-karar"))]]),
      "## E. Ana doğrulama sınıf sonuçları",
      table(["Görev","Sınıf","E0 Precision","Seçilen Precision","E0 Recall","Seçilen Recall","E0 F1","Seçilen F1"],
            [[LABELS[r],label,*[f(x[k]) for k in ("precision","recall","f1")
                             for x in (base(r)["validation"]["classes"][str(i)],m["validation"]["classes"][str(i)])]]
             for r,m in chosen.items() for i,label in enumerate(CLASSES)]),
      "## F. Horizon sonuçları",
      table(["Görev","Horizon","E0 Macro F1","Seçilen Macro F1","Fark"],
            [[LABELS[r],f"H{i}",f(b),f(x["macro_f1"]),f(x["macro_f1"]-b)]
             for r,m in chosen.items() for i,x in m["validation"]["horizons"].items()
             for b in [base(r)["validation"]["horizons"][i]["macro_f1"]]]),
      "## G. Ensemble",
      table(["Görev","Modeller","Alpha","CV F1","Ana F1","CV adaylığı"],
            [[LABELS[r],m["algorithm"],f(m["alpha"]),cv(m),val(m,"primary_f1"),
              "Tekil CV tarifine göre en az +0,005" if m["retain"] else "Tekil CV tarifine göre kazanım yetersiz"]
             for r in LABELS if (m:=named(r,"ensemble"))]),
      "## H. Logistic Regression yakınsaması",
      f'E0 sınırı 500, V2 sınırı {cfg["logistic_max_iter"]}. Mevcut SAGA, L2, C, eğitim medyanı, gösterge, ölçekleme, seyrek One-Hot ve fit kesimi korundu.',
      "CV ve varsa ana doğrulama n_iter, süre ve yakınsama uyarıları aşağıda.",
      table(["Fold","n_iter","Süre sn","Uyarı","Birincil F1"],
            [[a["stage"],x["n_iter"],f(x["seconds"])," / ".join(x["warnings"]) or "—",f(x["metrics"]["primary_f1"])]
             for a in attempts if a["spec"]["name"]=="yakinsama" and a["status"]=="success"
             for x in [read(Path(a["directory"])/"result.json")]]),
      "## I. Opsiyonel deneyler ve atlamalar",
      "E-FX yalnız doğrulanmış USD ve EUR alanlarını kullanabilir. TCMB duyuru doğrulaması örneklem temellidir.",
      table(["Deney","Gerekçe"],list(state["skipped"].items())),
      "## J. Dondurulan geliştirme adayları",
      table(["Görev","Sürüm","Algoritma","Tarif","CV F1","Ana F1","Accuracy","Düşüş / yatay / artış Recall","Gerekçe"],
            [[LABELS[r],m["version"],m["algorithm"],m["name"],cv(m),val(m,"primary_f1"),val(m,"accuracy"),
              " / ".join(f(m["validation"]["classes"][str(i)]["recall"]) for i in range(3)),m["reason"]]
             for r,m in chosen.items()]),
      "Model paketleri, açık özellik ve karar ağırlıkları, sınıf ağırlığı, ensemble ve SHA-256 bilgileri gelistirme_adaylari.json dosyasında.",
      "Accuracy kaybı 0,03’ü geçenler ve sınıf Recall değişimleri metrik kayıtlarında işaretlendi. "
      "0,005 adaylık ve 0,010 daha güçlü pratik kazanım sınırları istatistiksel anlamlılık testleri değildir.",
    ]
    if state["last_error"]:
        section.extend(["## Son hata",str(state["last_error"])])
    if state.get("protected_changed"):
        section.append("\n".join(state["protected_changed"]))
    tmp=report.with_suffix(".tmp")
    tmp.write_text("\n\n".join(section)+"\n",encoding="utf-8")
    tmp.replace(report)
    if chosen and time.time()<state["deadline_epoch"]-25:
        try:
            graphics(report.parent/"plots",chosen,methods,attempts,state["deadline_epoch"])
        except Exception as exc:
            write(report.parent/"grafik_durumu.json",{"error":str(exc)})

