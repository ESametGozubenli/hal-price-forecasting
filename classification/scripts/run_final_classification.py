"""Train and verify the six frozen classification packages in a detached Windows run."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from importlib.metadata import version
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid
import warnings

from final_classification_data import PROJECT, E0, HERE, TASKS, CUTOFF, assemble, freeze, v2, validate_windows
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.exceptions import ConvergenceWarning
from scipy.sparse import issparse
from common.data.dataset import select_features
from common.preprocessing.pipeline_factory import build_preprocessing_pipeline
from common.training.early_stopping import inner_split, choose_iterations
from common.training.model_registry import create_model

RUN=PROJECT/"classification/runs/final"
MODELS=PROJECT/"classification/models/final_classification"
REPORT=PROJECT/"reports/final_classification/NIHAI_SINIFLANDIRMA_KAPANIS_RAPORU.md"
CONFIG=PROJECT/"configs/final_classification/final_config.json"
FROZEN=CONFIG.with_name("frozen_model_recipes.json")
PY=PROJECT/".venv/Scripts/python.exe"
from final_classification_inference import infer


def schema_from(recipe):
    from common.data.dataset import DatasetSchema
    fields=recipe["feature_schema"].copy()
    for k in ("numeric","categorical","feature_order","keys","metadata","forbidden"):
        fields[k]=tuple(fields[k])
    schema=DatasetSchema(**fields)
    schema.check()
    return schema


def read_frozen():
    payload=v2.read(FROZEN)
    expect=FROZEN.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
    v2.require(v2.sha(FROZEN)==expect,"Nihai tarif manifest SHA-256")
    for res,r in payload["recipes"].items():
        v2.require(v2.token(r)==payload["recipe_sha256"][res],"Tarif hash "+res)
    return payload


def unit(req_path, recover=False):
    request=v2.read(Path(req_path))
    res=request["resolution"]
    recipes=read_frozen()
    recipe=recipes["recipes"][res]
    v2.require(recipes["recipe_sha256"][res]==request["recipe_sha256"],"Tarif değiştirilmiş")
    data=RUN/"input"/f"{res}.parquet"
    validation=data.with_suffix(".json")
    if request["role"]=="data":
        t=time.monotonic()
        frame,coverage=assemble(res,recipe)
        validate_windows(frame,schema_from(recipe))
        pending=data.with_suffix(".pending.parquet")
        frame.to_parquet(pending,index=False,compression="zstd")
        pending.replace(data)
        v2.dump(validation,{**coverage,"sha256":v2.sha(data),"recipe_sha256":request["recipe_sha256"],
                            "seconds":time.monotonic()-t})
        return
    directory=Path(req_path).parent
    config=v2.read(CONFIG)
    role=request["role"]
    f_meta=v2.read(validation)
    v2.require(v2.sha(data)==f_meta["sha256"],"Genişletilen geliştirme/test veri hash")
    schema=schema_from(recipe)
    frame=pd.read_parquet(data)
    mask=frame.evaluation_train if role=="evaluation" else frame.deployment_train
    tr=frame.loc[mask]
    cut=recipe["evaluation_fit_date"] if role=="evaluation" else recipe["deployment_fit_date"]
    v2.require(tr.label_available_at.le(cut).all() and tr.reference_date.lt(cut).all(),"Fit erişim kesimi")
    if role=="evaluation":
        v2.require(not tr.partition.eq(3).any(),"Test hedefleri eğitimde")
        val=frame.loc[frame.partition.eq(3)]
    else:
        val=None
    del frame
    t=time.monotonic()
    profile=recipe["profile"]
    algo=recipe["algorithm"]
    params=profile["model_params"].copy()

    if recover:
        v2.require((res, role)==("daily","evaluation") and not (directory/"result.json").exists(),
                   "Kurtarma yalnız tamamlanmamış kısa vadeli tarihsel pakete uygulanır")
        manifest=directory/"SHA256SUMS.txt"
        recorded=[row.split("  ",1) for row in manifest.read_text(encoding="utf-8").splitlines()]
        v2.require({name for _,name in recorded}=={"pipeline.joblib","metadata.json","feature_schema.json",
                   "feature_allowlist.json","class_mapping.json","sample_inputs.parquet","sample_output.parquet"}
                   and all(v2.sha(directory/name)==digest for digest,name in recorded),
                   "Kaydedilmiş paket dosyaları ve SHA-256 değerleri")
        m=v2.read(directory/"metadata.json")
        runtime_fields={"data_version","early_stopping","horizons"}
        matching=(all(v2.token(m[k])==v2.token(recipe[k]) for k in recipe.keys()-runtime_fields)
                  and m["horizons"]==[] and m["early_stopping"]["status"]=="tuned_on_inner_training"
                  and m["early_stopping"]["iterations"]==m["effective_params"]["iterations"]
                  and 0<m["effective_params"]["iterations"]<=profile["model_params"]["iterations"]
                  and all(m["effective_params"][k]==v for k,v in params.items() if k!="iterations")
                  and m["frozen_recipe_sha256"]==request["recipe_sha256"]
                  and m["data_sha256"]==f_meta["sha256"] and m["role"]==role
                  and m["training_cutoff"]==cut and m["training_rows"]==len(tr)
                  and m["data_version"]=="Resul-v17-Burak-v17.1-strict-historical-extension")
        v2.require(matching,"Kayıtlı modelin tarifi, veri sürümü veya eğitim kapsamı uyuşmuyor")
        calls=[json.loads(x) for x in (directory/"calls.jsonl").read_text(encoding="utf-8").splitlines()]
        v2.require([x["kind"] for x in calls]==["inner_fit","outer_fit"],"Tek temel eğitim kaydı")
        payload=joblib.load(directory/"pipeline.joblib")
        n_fit_seconds=(datetime.fromisoformat(v2.read(RUN/"status.json")["last_heartbeat"])-
                       datetime.fromisoformat(calls[0]["at"])).total_seconds()
        finalize_package(directory, request, recipe, f_meta, schema, m, payload["model"],
                         payload["preprocessing"], tr, val, t, recovered_fit_seconds=n_fit_seconds)
        return

    def event(kind, **attrs):
        with (directory/"calls.jsonl").open("a",encoding="utf-8") as p:
            p.write(json.dumps({"kind":kind,"at":v2.at(),**attrs})+"\n")

    def make(values, cls_weights):
        local=values.copy()
        if cls_weights is not None:
            local["class_weights"]=cls_weights
        return create_model("classification",algo,local,random_state=profile["random_state"],n_jobs=profile["n_jobs"],
                            categorical=schema.categorical,device=profile["device"])
    def pre():
        return build_preprocessing_pipeline("classification",algo,schema,profile["preprocessing"])

    actual_weights=v2.class_weights(tr.label,recipe["class_weight"])
    early={"status":"not_applicable"}
    if algo=="catboost":
        policy=config["early_stopping"]
        holdout=inner_split(tr,schema,"full",cut,policy["calendar_fraction"])
        def make_inner():
            inner_weights=v2.class_weights(holdout.train.label,recipe["class_weight"])
            model=make(params,inner_weights)
            event("inner_fit",class_weights=inner_weights)
            return model
        it,early=choose_iterations(algo,holdout,schema,pre(),make_inner,policy["patience"],
                                   min(params["iterations"],policy["fallback_iterations"]))
        params["iterations"]=it
    preprocessor=pre()
    y=tr.label.to_numpy()
    x=preprocessor.fit_transform(select_features(tr,schema),y)
    if algo=="logistic":
        v2.require(issparse(x) and np.isfinite(x.data).all(),"Logistic seyrek ve sonlu matris")
        scaler=preprocessor.named_transformers_["numeric"].named_steps["scaler"]
        v2.require(np.isfinite(scaler.scale_).all() and (scaler.scale_>0).all(),"Logistic scaler")
    model=make(params,actual_weights)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",ConvergenceWarning)
        event("outer_fit",class_weights=actual_weights)
        model.fit(x,y)
    del x
    warn=[str(w.message) for w in caught]
    if algo=="logistic":
        v2.require(np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all(),"Sonlu Logistic katsayıları")
    v2.require(np.array_equal(model.classes_,recipe["class_order"]),"Eğitilmiş model sınıf sırası")
    pipeline=directory/"pipeline.joblib"
    joblib.dump({"model":model,"preprocessing":preprocessor},pipeline,compress=3)
    m={**recipe,"role":role,"artifact_version":f'classification-final-1-{recipe["folder"]}-{role}',
       "training_cutoff":cut,"data_snapshot":"2026-10-26","data_version":"Resul-v17-Burak-v17.1-strict-historical-extension",
       "training_rows":len(tr),"data_sha256":f_meta["sha256"],"frozen_recipe_sha256":request["recipe_sha256"],
       "effective_params":params,"effective_class_weights":actual_weights,"early_stopping":early,
       "supported_series":sorted(tr.series_id.unique().tolist()),"supported_categories":sorted(tr.category.unique().tolist()),
       "horizons":[] if res=="daily" else list(range(1,5 if res=="weekly" else 7)),
       "python":sys.version,"libraries":{p:version(p) for p in v2.LIBS},
       "n_iter":np.asarray(getattr(model,"n_iter_",[])).tolist(),"warnings":warn,
       "limitations":["Olasılıklar kalibrasyon garantisi taşımaz.",
                      "Tahmin anında yeterli ve doğrulanmış geçmiş HAL verisi gerekir.",
                      "Değerlendirme modeli retrospektif kapsam içindir." if role=="evaluation" else
                      "Deployment geçmiş hedeflerle eğitildi. Bağımsız performans değerlendirme paketindedir."]}
    v2.dump(directory/"metadata.json",m)
    v2.dump(directory/"feature_schema.json",recipe["feature_schema"])
    v2.dump(directory/"feature_allowlist.json",recipe["feature_allowlist"])
    v2.dump(directory/"class_mapping.json",{"classes":m["classes"],"class_order":m["class_order"],"threshold_pct":m["threshold"]})
    pack=[pipeline,directory/"metadata.json",directory/"feature_schema.json",directory/"feature_allowlist.json",directory/"class_mapping.json"]
    manifest=directory/"SHA256SUMS.txt"
    def checksum():
        manifest.write_text("".join(f"{v2.sha(p)}  {p.name}\n" for p in pack),encoding="utf-8")
    checksum()
    cols=list(dict.fromkeys([*schema.primary_key,schema.start,schema.end,*schema.features]))
    pool=(val if val is not None else tr)
    pool=pool.loc[pool.series_id.isin(m["supported_series"])]
    if res=="daily":
        sample=pool.iloc[:24]
    else:
        sample=pool.groupby("horizon",observed=True).head(4)
    sample=sample[cols].reset_index(drop=True)
    # Expected sample uses the in-memory fit, before production interface reload.
    direct=model.predict_proba(preprocessor.transform(select_features(sample,schema)))
    expected=sample[[*schema.primary_key,schema.start,schema.end]].copy()
    if res!="daily":
        expected["horizon"]=expected.horizon.astype("int8")
    if res=="monthly":
        expected["target_month"]=expected.target_start_date.dt.strftime("%Y-%m")
    expected[["prob_0","prob_1","prob_2"]]=direct
    expected["prediction"]=np.argmax(direct*np.asarray(recipe["weights"]),axis=1).astype("int8")
    expected["validity"]="valid"
    expected["model_version"]=m["artifact_version"]
    expected["data_observed_through"]=pd.Timestamp(m["data_snapshot"])
    for name,out in [("sample_inputs.parquet",sample),("sample_output.parquet",expected)]:
        p=directory/name
        out.to_parquet(p,index=False)
        pack.append(p)
    checksum()

    finalize_package(directory,request,recipe,f_meta,schema,m,model,preprocessor,tr,val,t)


def finalize_package(directory, request, recipe, f_meta, schema, m, model, preprocessor, tr, val, t,
                     recovered_fit_seconds=None):
    role,res=request["role"],request["resolution"]
    pipeline=directory/"pipeline.joblib"
    manifest=directory/"SHA256SUMS.txt"
    pack=[directory/line.split("  ",1)[1] for line in manifest.read_text(encoding="utf-8").splitlines()]
    def checksum():
        manifest.write_text("".join(f"{v2.sha(p)}  {p.name}\n" for p in pack),encoding="utf-8")
    reload=subprocess.run([str(PY),"-B",str(HERE/"final_classification_inference.py"),str(directory)],cwd=PROJECT,
                          capture_output=True,text=True,encoding="utf-8",timeout=80,creationflags=subprocess.CREATE_NO_WINDOW)
    v2.require(reload.returncode==0,"Ayrı oturum yeniden yükleme: "+reload.stderr)
    v2.dump(directory/"reload.json",{"status":"passed","samples":len(pd.read_parquet(directory/"sample_output.parquet")),"log":reload.stdout.strip()})
    pack.append(directory/"reload.json")
    score={}
    if role=="evaluation":
        p=model.predict_proba(preprocessor.transform(select_features(val,schema)))
        v2.require(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-6,rtol=0),"Tarihsel olasılıklar")
        pred=val[[*schema.primary_key,schema.start,schema.end,"category","label"]].copy()
        pred[["prob_0","prob_1","prob_2"]]=p
        pred["prediction"]=np.argmax(p*np.asarray(recipe["weights"]),axis=1).astype("int8")
        pred["dummy"]=int(np.bincount(tr.label.to_numpy(),minlength=3).argmax())
        scorer=v2.Scoring(pred,res)
        score={"model":scorer.all(pred.prediction),"dummy":scorer.all(pred.dummy),
               "common_rows":len(pred),"eligible_coverage":1.0,"nominal_coverage":len(pred)/f_meta["nominal_test_keys"],
               "category":{k:v2.Scoring(g,res).all(g.prediction) if res=="daily" or
                              g.horizon.nunique()==len(m["horizons"]) else
                              {"general":v2.score_confusion(np.bincount(g.label.to_numpy()*3+g.prediction.to_numpy(),
                                                          minlength=9).reshape(3,3))}
                           for k,g in pred.groupby("category",observed=True)}}
        p_file=directory/"historical_predictions.parquet"
        pred.to_parquet(p_file,index=False,compression="zstd")
        pack.append(p_file)
        v2.dump(directory/"historical_metrics.json",score)
        pack.append(directory/"historical_metrics.json")
    checksum()
    v2.dump(directory/"result.json",{"status":"success","role":role,"resolution":res,
         "recipe_sha256":request["recipe_sha256"],"data_sha256":f_meta["sha256"],"training_cutoff":m["training_cutoff"],
         "training_rows":len(tr),"seconds":time.monotonic()-t+(recovered_fit_seconds or 0),"metrics":score,
         "original_fit_elapsed_estimate_seconds":recovered_fit_seconds,
         "recovered_without_refit":recovered_fit_seconds is not None,"n_iter":m["n_iter"],"warnings":m["warnings"],
         "inner_calls":int(recipe["algorithm"]=="catboost" and m["early_stopping"]["status"]=="tuned_on_inner_training"),
         "pipeline_sha256":v2.sha(pipeline),"package_manifest_sha256":v2.sha(manifest)})




class Run:
    def __init__(self, resume=False):
        self.identity=v2.process_identity(os.getpid())
        v2.require(self.identity and Path(self.identity["cwd"]).resolve()==PROJECT.resolve(),"Proje çalışma dizini")
        self.config=v2.read(CONFIG)
        self.frozen=read_frozen()
        self.checkpoint=RUN/"checkpoint.json"
        identity=v2.token({"frozen":v2.sha(FROZEN),"config":v2.sha(CONFIG),"code":
                           {n:v2.sha(HERE/n) for n in ("run_final_classification.py","final_classification_data.py",
                                                      "final_classification_inference.py","final_classification_report.py")}})
        if self.checkpoint.exists():
            self.cp=v2.read(self.checkpoint)
            v2.require(self.cp["signature"]==identity,"Resume imzası")
            v2.require(self.cp.get("status")!="COMPLETED" and not v2.same_process(self.cp.get("worker")),"Tamamlanmış veya çalışan görev")
        else:
            start=self.identity["creation_epoch"]
            self.cp={"run_id":"classification-final-"+uuid.uuid4().hex[:10],"signature":identity,"start":start,
                     "deadline":start+self.config["budget_seconds"],"steps":{},"worker":None}
        if resume:
            recovery=self.cp.get("recovery")
            v2.require(recovery and not recovery.get("resumed_at") and
                       self.cp["status"]=="FAILED" and self.cp["steps"]["evaluation/daily"]["status"]=="success",
                       "Yetkili tek seferlik kurtarma ve doğrulanmış kısa vadeli model gerekli")
            recovery["resumed_at"]=self.identity["creation_epoch"]
            recovery["additional_budget_seconds"]=self.config["budget_seconds"]
            self.cp["deadline"]=recovery["resumed_at"]+recovery["additional_budget_seconds"]
        self.deadline=time.monotonic()+max(0,self.cp["deadline"]-time.time())
        self.status="INITIALIZING"
        self.stage="Başlangıç ve tarif doğrulama"
        self.active=None
        self.error=None
        self.heartbeat=0
        self.save()
        v2.dump(RUN/"process.json",{**self.identity,"run_id":self.cp["run_id"],"python":sys.executable,"prefix":sys.prefix})
        self.beat(True)

    def remaining(self):
        return max(0.,min(self.deadline-time.monotonic(),self.cp["deadline"]-time.time()))

    def save(self):
        self.cp["status"]=self.status
        v2.dump(self.checkpoint,self.cp)

    def beat(self, force=False):
        if force or time.monotonic()-self.heartbeat>=5:
            self.heartbeat=time.monotonic()
            good=[n for n,record in self.cp["steps"].items() if not n.startswith("data/") and record["status"]=="success"]
            v2.dump(RUN/"status.json",{"run_id":self.cp["run_id"],"pid":self.identity["pid"],
                    "process_creation_time":self.identity["creation_time"],"start_time":v2.at(self.cp["start"]),
                    "last_heartbeat":v2.at(),"status":self.status,"stage":self.stage,"current":self.active,
                    "completed_base_fits":len(good),"completed":good,
                    "pending":[s for s in self.frozen["fit_plan"] if s not in good],
                    "elapsed_seconds":self.config["budget_seconds"]-self.remaining(),"remaining_seconds":self.remaining(),
                    "session_start_time":self.identity["creation_time"],"recovery":self.cp.get("recovery"),
                    "worker":self.cp["worker"],"last_error":self.error,"report":str(REPORT),"report_exists":REPORT.exists(),
                    "log":str(RUN/"run.log"),"checkpoint":str(self.checkpoint)})

    def log(self, message):
        print(v2.at(),message,flush=True)

    @staticmethod
    def kill(proc):
        try:
            children=psutil.Process(proc.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children=[]
        for c in reversed(children):
            try:
                c.kill()
            except psutil.NoSuchProcess:
                pass
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=15)

    def valid(self, role, res, path):
        if role=="data":
            f=RUN/"input"/f"{res}.parquet"
            record=f.with_suffix(".json")
            return f.exists() and record.exists() and v2.sha(f)==v2.read(record)["sha256"] and (
                v2.read(record)["recipe_sha256"]==self.frozen["recipe_sha256"][res])
        out=path/"result.json"
        if not out.exists():
            return False
        r=v2.read(out)
        if r["status"]!="success" or r["recipe_sha256"]!=self.frozen["recipe_sha256"][res]:
            return False
        manifest=path/"SHA256SUMS.txt"
        return (v2.sha(manifest)==r["package_manifest_sha256"] and all(
            v2.sha(path/name)==digest for digest,name in (row.split("  ",1) for row in manifest.read_text(encoding="utf-8").splitlines())))

    def step(self,role,res):
        key=f"{role}/{res}"
        final=MODELS/role/TASKS[res] if role!="data" else None
        if final and final.exists():
            v2.require(self.valid(role,res,final),"Tamamlanmış model bütünlüğü "+key)
            self.cp["steps"][key]={"status":"success","path":str(final)}
            self.save()
            return
        old=self.cp["steps"].get(key)
        if old and self.valid(role,res,Path(old["path"])):
            if final:
                final.parent.mkdir(parents=True,exist_ok=True)
                Path(old["path"]).rename(final)
            self.cp["steps"][key]={"status":"success","path":str(final or old["path"])}
            self.save()
            return
        estimate=self.config["estimate_seconds"][role][res]
        if self.remaining()<estimate+self.config["report_reserve_seconds"]:
            raise TimeoutError(f"{key}: {estimate} sn tahmin ve rapor rezervi kalan süreye sığmıyor")
        # Keep interrupted attempts isolated so that a published package is never overwritten.
        work=RUN/"attempts"/f"{role}-{res}-{uuid.uuid4().hex[:8]}"
        work.mkdir(parents=True)
        (RUN/"input").mkdir(exist_ok=True)
        req=work/"request.json"
        v2.dump(req,{"role":role,"resolution":res,"recipe_sha256":self.frozen["recipe_sha256"][res]})
        self.cp["steps"][key]={"status":"running","path":str(work),"estimated_seconds":estimate}
        self.stage={"data":"Tarihsel veri sözleşmesi ve kapsam denetimi","evaluation":"Tarihsel değerlendirme",
                    "deployment":"Deployment eğitimi"}[role]
        self.active={"task":res,"algorithm":self.frozen["recipes"][res]["algorithm"],"operation":role}
        self.save()
        self.beat(True)
        self.log(f"{key} başlatıldı. Tahmin {estimate} sn.")
        with (work/"worker.log").open("ab") as log:
            proc=subprocess.Popen([str(PY),"-B","-u",str(Path(__file__)),"--unit",str(req)],cwd=PROJECT,
                                  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                  creationflags=subprocess.CREATE_NO_WINDOW)
            self.cp["worker"]=v2.process_identity(proc.pid)
            self.save()
            try:
                while proc.poll() is None:
                    self.beat()
                    if self.remaining()<=self.config["report_reserve_seconds"]:
                        raise TimeoutError(f"{key}: rapor rezervi başladı")
                    time.sleep(.7)
            except BaseException:
                self.kill(proc)
                self.cp["steps"][key]["status"]="interrupted"
                raise
            finally:
                self.cp["worker"]=None
                self.save()
        if proc.returncode or not self.valid(role,res,work):
            self.cp["steps"][key]["status"]="failed"
            self.save()
            details=(work/"worker.log").read_text(encoding="utf-8",errors="replace").splitlines()[-6:]
            raise RuntimeError(f"{key}: {' '.join(details)}")
        if final:
            final.parent.mkdir(parents=True,exist_ok=True)
            work.rename(final)
        self.cp["steps"][key]={"status":"success","path":str(final or work)}
        self.save()
        self.beat(True)
        self.log(f"{key} doğrulandı.")

    def execute(self):
        from final_classification_report import close
        try:
            v2.require(not v2.same_process(v2.read(PROJECT/"classification/runs/v2/process.json")),"V2 işlemi aktif")
            v2.require(all(v2.sha(Path(p))==d for p,d in self.frozen["protected"].items()),"Korunan giriş SHA-256")
            v2.require(self.config["budget_seconds"]==3600 and self.config["goal_minutes"]==45,"Süre bütçesi")
            self.status="RUNNING"
            self.stage="Tarif sabitlendi"
            self.beat(True)
            self.log("Başlangıç kontrolleri geçti. Altı temel fit planlandı.")
            for res in TASKS:
                if not (MODELS/"deployment"/TASKS[res]).exists():
                    self.step("data",res)
            for role in ("evaluation","deployment"):
                for res in TASKS:
                    self.step(role,res)
            self.status="COMPLETED"
        except TimeoutError as e:
            self.status="TIME_BUDGET_EXHAUSTED"
            self.error=str(e)
        except KeyboardInterrupt:
            self.status="STOPPED"
            self.error="Çalıştırma kesildi"
        except Exception as e:
            self.status="FAILED"
            self.error=str(e)
            traceback.print_exc()
        self.active=None
        self.stage="Rapor ve bütünlük"
        try:
            close(self)
        except Exception:
            self.status="FAILED"
            self.error=traceback.format_exc()[-2000:]
            traceback.print_exc()
        self.save()
        self.beat(True)
        self.log(self.status)


def main():
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run",action="store_true")
    action.add_argument("--freeze-to",type=Path)
    action.add_argument("--unit")
    action.add_argument("--recover-unit")
    action.add_argument("--resume-recovery",action="store_true")
    args=parser.parse_args()
    if args.freeze_to:
        x=freeze()
        v2.dump(args.freeze_to,x)
        args.freeze_to.with_suffix(".sha256").write_text(f"{v2.sha(args.freeze_to)}  {args.freeze_to.name}\n",encoding="utf-8")
        print("Başlangıç kontrolleri geçti. Altı temel fit. Tarihsel veri etiketleri henüz açılmadı.")
        return
    if args.unit or args.recover_unit:
        unit(args.unit or args.recover_unit,recover=bool(args.recover_unit))
        return
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/"run.lock").open("a+b") as lock:
        if lock.tell()==0:
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return
        os.environ["PYTHONIOENCODING"]="utf-8"
        with (RUN/"run.log").open("a",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
            Run(resume=args.resume_recovery).execute()


if __name__=="__main__":
    main()


