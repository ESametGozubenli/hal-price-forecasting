"""Independent V3 studies reusing the existing training, split and archive contracts."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from common.data.contracts import validate_contract
from common.data.dataset import DatasetSchema, load_dataset, select_features
from common.preprocessing.pipeline_factory import build_preprocessing_pipeline, validate_training_features
from common.evaluation.metrics import regression_metrics
from common.splitting.temporal import Fold, day, split_fold, validate_windows
from common.training import cli
from common.training.artifacts import digest, write_json
from common.training.checkpoints import Journal, atomic_json, identity, serial_lock
from common.training.early_stopping import ITERATIONS, choose_iterations, inner_split
from common.training.hyperparameters import profiles
from common.training.model_registry import create_model
from common.training.selection import available_predictions, primary_metrics
from common.training.training_runner import application_training_rows
from common.utils.resources import resources, versions
from common.utils.training_resources import check_budget, monitor, snapshot
from v2_model import MonthlyPriceModel, reference_table, reference_values
from v3_system import ForecastSystem, derived_ratios

PROJECT = Path(__file__).resolve().parents[3]
WORK = Path(__file__).resolve().parent
OUTPUT = WORK / "output"
CONFIG = OUTPUT / "configs"
RESULT = OUTPUT / "results"
REPORT = OUTPUT / "reports"
MODELS = OUTPUT / "models"
V1 = PROJECT / "regression/results/burak_17_1"
V2 = PROJECT / "regression/results/monthly_v2"
INPUT = PROJECT / "data/regression/burak_17_1"
KEYS = ["fold","series_id","forecast_origin","horizon","target_start","target_end"]
PHASES = ("daily","weekly","monthly")
ARCHIVE = {"V1":"burak_17_1","V2":"monthly_v2"}
MAX_H = {"daily":7,"weekly":4,"monthly":6}
CHANNEL = {"Naive":"baseline_reference","Seasonal Naive":"baseline_seasonal"}


def log(s):
    print(f"{datetime.now().astimezone():%H:%M:%S} {s}",flush=True)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def csv(name, rows):
    pd.DataFrame(rows).to_csv(REPORT/f"{name}.csv",index=False,encoding="utf-8-sig")


def verify_protected():
    path = CONFIG/"protected.json"
    if path.exists():
        proof=read(path)
        for file,expected in proof.items():
            assert digest(file)==expected,file
        return len(proof)
    proof={str(PROJECT/row["path"]):row["Hash"].lower() for row in
           read(PROJECT/"reports/stage_06_training_infrastructure/PROTECTED_SHA256.json")}
    for file,expected in proof.items():
        assert digest(file)==expected,file
    for version in ARCHIVE.values():
        for file in (PROJECT/"regression/models"/version).rglob("*"):
            if file.is_file():
                proof[str(file)]=digest(file)
    for root, glob in ((V1,"selection-*"),(PROJECT/"configs/monthly_v2","*"),
                       (PROJECT/"reports/monthly_v2","tarihsel_test.csv"),
                       (PROJECT/"reports/stage_07_09_regression/final","tarihsel_test.csv"),
                       (INPUT/"adapter","*.parquet")):
        for file in root.glob(glob):
            if file.is_file():
                proof[str(file)]=digest(file)
    for key in ("training_config.json","daily_config.json","weekly_config.json","monthly_config.json",
                "project_scope.json","burak_17_1_training_scope.json"):
        file=PROJECT/"configs"/key
        proof[str(file)]=digest(file)
    for root in (V1,V2):
        for status in root.glob("*/status.json"):
            state=read(status)
            if state["status"]!="COMPLETED":
                continue
            sub=Journal(root,state["identity"]).completed()
            assert sub is not None,status
            proof[str(status)]=digest(status)
            for name,value in state["files"].items():
                proof[str(sub/name)]=value
    for version,count in (("V1",6),("V2",2)):
        base=PROJECT/"regression/models"/ARCHIVE[version]/"deployment"
        paths=list(base.rglob("SHA256.json"))
        assert len(paths)==count,(version,len(paths))
        for path in paths:
            for name,sha in read(path).items():
                assert digest(path.parent/name)==sha,(path,name)
    atomic_json(CONFIG/"protected.json",proof)
    return len(proof)


def e3_audit():
    provenance=pd.read_csv(INPUT/"source/external_source_availability.csv").iloc[:3].copy()
    manifest=read(INPUT/"adapter/final_manifest.json")["tasks"]
    schema=read(INPUT/"source/feature_schema.json")["resolutions"]
    rows=[]
    for res in PHASES:
        cfg=cli._config(f"{res}_config")["tasks"]["regression"]["external_experiments"]["E3"]
        p=INPUT/"adapter"/f"{res}.parquet"
        group=next(i["groups"]["E3"] for i in manifest if i["resolution"]==res)
        roles=group["schema"]["external"]
        names=list(roles)
        assert names and set(names)==set(schema[res]["experiments"]["E3"]["external_X"])
        columns=list(dict.fromkeys(["reference_date",*names,*roles.values()]))
        frame=pd.read_parquet(p,columns=columns)
        late=sum(int((frame[name].notna() &
                       (frame[roles[name]].isna() | frame[roles[name]].gt(frame.reference_date))).sum()) for name in names)
        rows.append(dict(resolution=res,features=len(names),rows=len(frame),status=cfg["status"],
                         recorded_late_cells=late,missing_cells=int(frame[names].isna().sum().sum()),
                         verified_historical_vintages=False,run="skipped"))
        del frame
    csv("e3_kapsam",rows)
    provenance.to_csv(REPORT/"e3_kaynaklar.csv",index=False,encoding="utf-8-sig")
    report="""# E3 erişilebilirlik kararı

USD ve EUR değerleri TCMB gösterge satış serisi, motorin EPDK EBİS OPET İstanbul Avrupa serisidir. Kaynak kapsamı, gecikme varsayımı ve revizyon durumu `e3_kaynaklar.csv` dosyasındadır. İzin listeleri paketle eşleştirildi. `e3_kapsam.csv` içindeki zaman denetimi yalnız arşivde kodlanmış erişilebilirlik sütunlarını doğrular.

TCMB iş günü kur ilanı ve ertesi gün Resmî Gazete yayını için genel politika yayınlıyor. Bu bilgi +1 takvim günü yaklaşımını destekler. Burak arşivinin her değeri için ilk yayımlanan sürüm ve sonradan yapılan düzeltmeler ayrıca eşleştirilmedi. [TCMB gösterge kurları](https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB%20TR/Main%20Menu/Temel%20Faaliyetler/Doviz%20Efektif/Doviz%20ve%20Efektif%20Piyasalari/Gosterge%20Niteligindeki%20Kurlar)

EPDK raporu il, marka ve tarih filtreleriyle bayi fiyatı sorgulatıyor. Eldeki 1.252 kaydın her biri için ilk bildirim zamanı, yürürlük ve düzeltme zinciri doğrulanamadı. Boş günlerde son değeri taşımanın tarihsel geçerliliği de açık. [EPDK EBİS](https://bildirim.epdk.gov.tr/bildirim-portal/faces/pages/tarife/petrol/illereGorePetrolAkaryakitFiyatSorgula.xhtml)

E3 açılmadı. Gereken kanıt, as-of zaman damgalı kur bülteni ve motorin bildirim geçmişi, bunların arşiv satırlarına eşlenmesi ve gecikme/revizyon sınırlarının tekrarlanabilir denetimidir.
"""
    (REPORT/"E3_DENETIMI.md").write_text(report,encoding="utf-8")


def rowset(frame, cutoff=None):
    if cutoff:
        frame=available_predictions(frame,cutoff)
    frame=frame.assign(**{k:pd.to_datetime(frame[k],format="ISO8601") for k in
                         ("forecast_origin","target_start","target_end","target_available_at")})
    return frame.set_index(KEYS,verify_integrity=True)


def score(frame, res, col="prediction"):
    fresh=frame if col=="prediction" else frame.assign(prediction=frame[col])
    if "fold" not in fresh:
        fresh=fresh.reset_index()
    if "series_id" not in fresh:
        fresh=fresh.reset_index()
    folds={k:primary_metrics(v,"regression",res) for k,v in fresh.groupby("fold")}
    result=regression_metrics(fresh.actual,fresh.prediction,fresh.series_id)
    return {**result,"primary":float(np.mean(list(folds.values()))) if folds else np.nan,
            "std":float(np.std(list(folds.values()))) if folds else np.nan,"folds":folds}


def common(a,b, mask_a="prediction",mask_b="prediction"):
    idx=a.index.intersection(b.index,sort=False)
    a,b=a.loc[idx],b.loc[idx]
    assert np.allclose(a.actual,b.actual,rtol=1e-9,atol=1e-9,equal_nan=True)
    good=np.isfinite(a.actual)&np.isfinite(a[mask_a])&np.isfinite(b[mask_b])
    return a.loc[good],b.loc[good]


def fit_profile(item, algo, representation="nominal", reference=None):
    cfg=cli.config_for(item,"E0",algo,"e0",True)
    return dict(algorithm=algo,representation=representation,reference=reference,
                params=cfg["model_params"],device=cfg["device"],n_jobs=cfg["n_jobs"],
                preprocessing=cfg["preprocessing"],ratios=[],fixed=None,decay=False)


class Task:
    def __init__(self,item):
        self.item=item
        self.res=item["resolution"]
        self.target=item["target_type"]
        self.tag=f"{self.res}-{self.target}"
        self.group=item["groups"]["E0"]
        self.schema=DatasetSchema(**self.group["schema"])
        self.settings=cli._config(f"{self.res}_config")
        self.policy=self.group["window_policy"]
        dates=self.settings["date_policy"]
        self.folds=[Fold(**x) for x in dates["folds"]]
        self.validation=Fold(**dates["validation"])
        self.test=Fold(**dates["final_test"])
        self.development=item["cv_selection_cutoff"]
        self.selection=item["test_selection_cutoff"]
        self.base=self.group["baseline_column"]
        self.seasonal=self.group["seasonal_baseline_column"]
        self.v1="V1-"+cli.read_frozen(V1,item)["algorithm"]
        self.v2=None
        self.frame=None
        self.cv={}
        self.val={}
        self.spec={}
        self.legacy_meta={}
        self.curves=[]
        self.reused=[]

    def archives(self):
        for phase in ("e0","validation"):
            stage=self.cv if phase=="e0" else self.val
            cut=self.development if phase=="e0" else self.selection
            for rows in cli.result_files(V1,self.item,{phase}).values():
                algo=rows[0][0]["algorithm"]
                name="V1-"+algo
                stage[name]=rowset(pd.concat([x[2] for x in rows],ignore_index=True),cut)
                if phase=="e0":
                    assert len(rows)==3
                    self.spec[name]=fit_profile(self.item,algo)
                    self.legacy_meta[name]=[row[1] for row in rows]
                self.reused.extend((name,phase,row[0]["fold"]) for row in rows)
        assert len(self.cv)==4 and self.v1 in self.val
        if self.res!="monthly":
            return
        old=read(PROJECT/"configs/monthly_v2"/f"selection-{self.target}.json")
        self.v2="V2-"+old["winner"]
        ledger=pd.read_csv(PROJECT/"reports/monthly_v2/fit_kaydi.csv")
        retained=set(ledger.loc[ledger.status.eq("COMPLETED"),"experiment_id"].dropna())
        cv_rows={}
        for p in V2.glob("*/status.json"):
            state=read(p)
            key=state["identity"]
            if key["target"]!=self.target or key["stage"] not in {"cv","validation"} or state["experiment_id"] not in retained:
                continue
            chosen=key["candidate"]
            if chosen["algorithm"] not in ("lightgbm","catboost","linear","xgboost"):
                continue
            sub=Journal(V2,key).completed()
            assert sub is not None and key["dataset"]==self.group["dataset_sha256"]
            name="V2-"+chosen["name"]
            frame=pd.read_csv(sub/"predictions.csv",dtype={"series_id":"string"})
            self.reused.append((name,key["stage"],key["fold"]["name"]))
            if key["stage"]=="validation":
                self.val[name]=rowset(frame,self.selection)
            else:
                cv_rows.setdefault(name,[]).append(frame)
                spec={k:chosen[k] for k in ("algorithm","representation","reference","params","device","preprocessing","fixed","decay")}
                self.spec[name]=spec|{"n_jobs":chosen["jobs"],"ratios":[]}
                self.legacy_meta.setdefault(name,[]).append(read(sub/"metadata.json"))
        for name,preds in cv_rows.items():
            if len(preds)==3:
                self.cv[name]=rowset(pd.concat(preds,ignore_index=True),self.development)
        assert self.v2 in self.cv and self.v2 in self.val

    def load(self):
        cfg=self.settings["tasks"]["regression"]
        path=self.group["data_path"]
        assert digest(path)==self.group["dataset_sha256"]==cfg["dataset_sha256"]
        validate_contract(cfg["data_contract"],self.schema,cli._config("project_scope")["source"]["sha256"])
        frame=load_dataset(path,self.schema)
        validate_windows(frame,self.schema)
        if self.res=="monthly":
            monthly=pd.read_parquet(INPUT/"source/monthly_price_observations.parquet")
            clean=pd.read_csv(PROJECT/"data/common/hal_fiyatlari_clean.csv", usecols=["date","series_id"])
            ref=reference_table(monthly,clean)
            for field in (self.base,self.seasonal,"_monthly_reference"):
                source=reference_values(frame,ref,self.target,field)
                if field in frame:
                    np.testing.assert_allclose(frame[field],source,atol=1e-8,rtol=1e-8,equal_nan=True)
                else:
                    frame[field]=source
        else:
            kind="min" if self.target=="minimum" else "max"
            safe_field=f"last_{kind}_price" if self.res=="daily" else f"{kind}_rolling_mean_7d"
            np.testing.assert_allclose(frame[self.base],frame[safe_field],atol=1e-7,rtol=1e-7,equal_nan=True)
            if self.res=="weekly":
                frame["_weekly_reference"]=frame[self.base].where(frame["record_count_7d"].ge(4))
        self.frame=frame
        for fold in (*self.folds,self.validation,self.test):
            a,b,proof=split_fold(frame,self.schema,fold,self.policy,validated=True)
            assert a[self.schema.available].le(day(fold.cutoff)).all()
            if fold in (self.validation,self.test):
                assert day(self.development if fold==self.validation else self.selection)<=day(proof["first_evaluation_origin"])
            del a,b

    def feature_experiment(self):
        k="min" if self.target=="minimum" else "max"
        if self.res=="monthly":
            result=[("v3_log_position",f"{k}_month_lag_1",f"{k}_month_roll_mean_3",True),
                    ("v3_relative_volatility",f"{k}_month_roll_std_3",f"{k}_month_roll_mean_3",False)]
        else:
            result=[("v3_log_position",f"last_{k}_price",f"{k}_rolling_mean_7d",True),
                    ("v3_relative_volatility",f"{k}_rolling_std_30d",f"{k}_rolling_mean_30d",False)]
        assert all(a in self.schema.features and b in self.schema.features for _,a,b,_ in result)
        return result

    def output_frame(self,data):
        s=self.schema
        frame=data[[s.series,s.origin,s.horizon,s.start,s.end,s.available,s.category,s.target,self.base,self.seasonal]].copy()
        frame.columns=["series_id","forecast_origin","horizon","target_start","target_end","target_available_at",
                       "category","actual","baseline_reference","baseline_seasonal"]
        frame["series_id"]=frame.series_id.astype("string")
        return frame

    def fit(self,spec,train,cutoff,*,fixed=None,pilot=False):
        raw=train
        ref=spec["reference"]
        if ref:
            raw=train.loc[np.isfinite(train[ref])&train[ref].gt(0)]
        s=self.schema
        data=derived_ratios(raw.copy(deep=False),spec["ratios"])
        if spec["ratios"]:
            extra=tuple(x[0] for x in spec["ratios"])
            s=replace(s,numeric=tuple(s.numeric)+extra,feature_order=s.features+extra)
        target=data[s.target]
        if spec["representation"]=="log":
            data=data.loc[target.gt(0)]
            target=np.log(data[s.target]/data[ref])
        elif spec["representation"]=="residual":
            target=target-data[ref]
        assert len(data) and np.isfinite(target).all()
        X=select_features(data,s)
        validate_training_features(X)
        algo=spec["algorithm"]
        params=dict(spec["params"])
        iteration=ITERATIONS.get(algo)
        jobs=spec["n_jobs"]
        started=monotonic()
        native=0
        early={"status":"disabled"}
        def pre():
            return build_preprocessing_pipeline("regression",algo,s,spec["preprocessing"])
        def model():
            return create_model("regression",algo,params,random_state=42,n_jobs=jobs,categorical=s.categorical,device=spec["device"])
        with threadpool_limits(limits=jobs), monitor(spec["device"]!="cpu") as peak:
            if iteration:
                if fixed or spec["fixed"] or pilot:
                    params[iteration]=20 if pilot else fixed or spec["fixed"]
                    early={"status":"fixed","iterations":params[iteration]}
                else:
                    inner=inner_split(data.assign(**{s.target:target}),s,self.policy,cutoff,
                                      profiles()["early_stopping"]["calendar_fraction"])
                    n,early=choose_iterations(algo,inner,s,pre(),model,profiles()["early_stopping"]["patience"],params[iteration])
                    params[iteration]=n
                    native+=int(early["status"]=="tuned_on_inner_training")
            pipe=Pipeline([("preprocessing",pre()),("model",model())])
            weights={}
            if spec["decay"]:
                age=(day(cutoff)-data[s.end]).dt.days
                assert age.ge(0).all()
                weights["model__sample_weight"]=np.exp2(-age/(36*365.2425/12))
            pipe.fit(X,target,**weights)
        return MonthlyPriceModel(pipe,spec["representation"],s.features,ref),dict(
            seconds=monotonic()-started,native_fits=native+1,training_n=len(X),early_stopping=early,
            fit_cutoff=cutoff,peak=peak,feature_order=list(s.features),parameters=pipe.named_steps["model"].get_params())
