"""Final monthly-minimum E-ALL fit and pre-test decision."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import combo_train as combo
import finish
import fx_train as fx
import run as r
import study as s
from common.splitting.temporal import split_fold
from common.training.artifacts import digest
from common.training.checkpoints import atomic_json, serial_lock

P = r.PROJECT
ROOT = Path(__file__).resolve().parent/"regression_close_work"
TAG = "monthly-minimum"
SCOPE = "E-ALL"
POLICY = {"timezone":"Europe/Istanbul","cutoff":"00:00","fx_calendar_days":1,
          "cpi_month_starts":2,"gfe_month_starts":3,"conditional":True}
DOCS = ["README.md","docs/PROJECT_STATUS.md","docs/PROJECT_ROADMAP.md","docs/DECISIONS.md","docs/EXPERIMENT_LOG.md"]


def configure():
    fx.ROOT = ROOT/"external_all"
    combo.BRANCHES[SCOPE] = "external_all"
    fx.configure()


def protection(check_docs=True):
    path = ROOT/"protected.json"
    if not path.exists():
        original = r.read(P/"configs/regression_v3/protected.json")
        for base in ("configs","data","regression/models","regression/results/external_fx",
                     "regression/results/external_e3","regression/results/external_cost",
                     "reports/final_e0_ml","reports/external_fx","reports/external_comparison",
                     "reports/regression_v3","reports/monthly_v2","reports/stage_07_09_regression",
                     "classification","clustering"):
            for file in (P/base).rglob("*"):
                if file.is_file() and not any(piece in {"__pycache__","external_all","final_regression"} for piece in file.parts):
                    original[str(file)] = digest(file)
        docs = {name:digest(P/name) for name in DOCS}
        for name in docs:
            original.pop(str(P/name),None)
        atomic_json(path,{"protected":original,"updated_docs_initial":docs})
    index=r.read(path)
    for file, value in index["protected"].items():
        assert digest(file)==value,file
    if check_docs:
        for name, value in index["updated_docs_initial"].items():
            assert digest(P/name)==value,name
    return len(index["protected"])


def merge_inputs():
    fxs=r.read(P/"configs/external_fx/feature_allowlist.json")[TAG]
    costs=r.read(P/"configs/external_cost/feature_allowlist.json")[TAG]
    fx_file=r.INPUT/"source/external_monthly.parquet"
    cost_file=P/"regression/results/external_cost/inputs/monthly.parquet"
    assert digest(fx_file)==fxs["parquet_sha256"]
    assert digest(cost_file)==costs["input_sha256"]
    fx_names=[name for name in fxs["columns"] if name in fxs["external_features"]]
    assert len(fx_names)==14 and all(x.startswith(("usd","eur")) for x in fx_names)
    fx_data=pd.read_parquet(fx_file,columns=["reference_date","fx_observation_date","fx_available_date",
                                             *fx_names]).set_index("reference_date",verify_integrity=True)
    cost_data=pd.read_parquet(cost_file)
    assert set(cost_data)==set(costs["external_features"])=={
        "cpi_annual_change_pct","cpi_monthly_change_pct","agri_input_change_3m_pct","gfe_genel_yillik_pct","gfe_monthly_pct"}
    date_key=pd.DatetimeIndex(cost_data.index)
    assert len(date_key)==129 and date_key.is_unique and date_key.equals(fx_data.index)
    release=pd.to_datetime(fx_data.fx_available_date)
    assert (release-pd.to_datetime(fx_data.fx_observation_date)).dt.days.eq(1).all()
    assert (release <= date_key).all()
    trace=pd.read_csv(P/"regression/results/external_cost/inputs/monthly_erisim.csv",parse_dates=[
        "reference_date","cpi_reference_month","cpi_assumed_available_date","gfe_reference_month","gfe_assumed_available_date"
    ]).set_index("reference_date",verify_integrity=True)
    assert date_key.equals(trace.index)
    for name,delay in (("cpi",2),("gfe",3)):
        expected=(pd.PeriodIndex(trace[f"{name}_reference_month"],freq="M")+delay).to_timestamp()
        assert expected.equals(pd.DatetimeIndex(trace[f"{name}_assumed_available_date"]))
        assert (expected<=date_key).all()
    merged=pd.concat([fx_data[fx_names],cost_data],axis=1,verify_integrity=True)
    pd.testing.assert_frame_equal(merged[fx_names],fx_data[fx_names],check_exact=True)
    pd.testing.assert_frame_equal(merged[cost_data.columns],cost_data,check_exact=True)
    target=fx.ROOT/"inputs"
    target.mkdir(exist_ok=True)
    file=target/"monthly.parquet"
    if file.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(file),merged,check_exact=True)
    else:
        merged.to_parquet(file)
    pd.concat([fx_data[["fx_observation_date","fx_available_date"]],trace],axis=1).to_csv(
        target/"monthly_erisim.csv",encoding="utf-8-sig")
    atomic_json(r.REPORT/"veri_kontrolu.json",{"rows":len(merged),"late":0,"unique":True,"fx_exact":True,
                "cost_exact":True,"forecast_rows_dropped":0,"policy":POLICY,
                "missing_per_feature":merged.isna().sum().to_dict(),"source_sha256":{"fx":digest(fx_file),"cost":digest(cost_file)}})
    return {"monthly":(list(merged.columns),merged,file)}


def decision_template(task,tables):
    pure_file=fx.BASE/f"{TAG}.json"
    assert digest(pure_file)==r.read(fx.BASE/"freeze_sha256.json")["choices"][pure_file.name]
    old=r.read(pure_file)
    name=old["candidate"]
    spec=dict(old["specs"][name])
    assert spec["algorithm"]=="lightgbm" and spec["representation"]=="residual" and spec["decay"]
    spec["n_jobs"]=spec.pop("jobs")
    del spec["name"],spec["stage"]
    spec["ratios"]=[]
    fields,data,source=tables["monthly"]
    assert list(task.schema.features)==old["feature_order"] and set(fields).isdisjoint(old["feature_order"])
    label=f"E-ALL-{name}"
    allow={TAG:{"external_features":{n:str(data[n].dtype) for n in fields},
               "columns":old["feature_order"]+fields,"base_features":old["feature_order"],"input_sha256":digest(source)}}
    combo.seal(r.CONFIG/"feature_allowlist.json",allow)
    result={"tag":TAG,"candidate":label,"specs":{label:spec},"source_e0":old,"rule":s.rep(label),
            "fixed_iterations":{label:old["fixed_iterations"][name]},"scope":SCOPE,"source_hash":old["source_hash"],
            "policy":POLICY,"availability":POLICY,"conditional":True,"input_sha256":digest(source),
            "allowlist_sha256":digest(r.CONFIG/"feature_allowlist.json")}
    combo.seal(r.CONFIG/"tarif.json",result)
    return result


def old_root(ref):
    return P/"regression/results"/{"E-FX":"external_fx","E3":"external_e3","E-COST":"external_cost"}[ref]


def choose(task,template,rows):
    scores=pd.DataFrame(rows)
    scores=scores.loc[scores.scope.eq("ikili ortak")].copy()
    refs={}
    for ref in ("E0","E-FX","E3","E-COST"):
        own=scores.loc[scores.reference.eq(ref)].pivot(index="stage",columns="model",values="primary")
        gain=100*(own[ref]-own[SCOPE])/own[ref]
        refs[ref]={"cv_primary":float(own.at["cv",ref]),"validation_primary":float(own.at["validation",ref]),
                   "cv_gain_pct":float(gain.cv),"validation_gain_pct":float(gain.validation),
                   "meets":bool(gain.validation>1 and gain.cv>=-1)}
    strongest=min(("E-FX","E3","E-COST"),key=lambda x:(refs[x]["validation_primary"],refs[x]["cv_primary"]))
    selected=template|{"development_gains":refs,"best_reference":strongest,
                       "development_decision":refs["E0"]["meets"] and refs[strongest]["meets"],
                       "selection_rule":"Ana doğrulamada >%1 iyileşme ve CV’de en çok %1 gerileme, E0 ve en güçlü geliştirme referansına karşı."}
    combo.seal(r.CONFIG/f"{TAG}.json",selected)
    gate=r.CONFIG/"freeze_sha256.json"
    values={"choices":{f"{TAG}.json":digest(r.CONFIG/f"{TAG}.json")},
            "allowlist_sha256":selected["allowlist_sha256"],"input_sha256":selected["input_sha256"]}
    if not gate.exists():
        atomic_json(gate,values|{"frozen_at":datetime.now(timezone.utc).isoformat()})
    assert all(r.read(gate)[k]==v for k,v in values.items())
    return selected


def fit(task,selected,fold,stage,fixed):
    # Existing V3 helper expects six frozen choices. Keep that guard in the original code
    # and supply a one-task verified fit here using the same training and serialization functions.
    import joblib
    from common.training.training_runner import application_training_rows
    from common.training.checkpoints import Journal
    from common.utils.training_resources import snapshot,check_budget
    name=selected["candidate"]
    spec=selected["specs"][name]
    gate=r.read(r.CONFIG/"freeze_sha256.json")
    assert gate["choices"]=={f"{TAG}.json":digest(r.CONFIG/f"{TAG}.json")}
    assert gate["allowlist_sha256"]==digest(r.CONFIG/"feature_allowlist.json")
    journal=Journal(r.RESULT,{"scope":SCOPE,"tag":TAG,"stage":stage,"split":fold.name if fold else "deployment",
                              "data":selected["source_hash"],"external_sha256":gate["input_sha256"],"spec":spec,"fixed":fixed})
    path=journal.completed()
    if path:
        return pd.read_csv(path/"predictions.csv",dtype={"series_id":"string"}),r.read(path/"metadata.json"),path
    start=datetime.now(timezone.utc)
    path=journal.start()
    path.mkdir()
    try:
        if fold:
            train,evaluation,proof=split_fold(task.frame,task.schema,fold,task.policy,validated=True)
            cutoff=fold.cutoff
        else:
            deploy=task.item["deployment"]
            cutoff=deploy["model_fit_cutoff"]
            train=application_training_rows(task.frame.loc[task.frame[task.schema.end].le(deploy["last_known_source_date"])],
                                            task.schema,r.day(cutoff),task.policy)
            evaluation=train.tail(3000)
            proof={"source_end":deploy["last_known_source_date"]}
        check_budget(snapshot(fx.ROOT,gpu=False),r.profiles()["resources"],spec["device"],
                     estimated_dense_bytes=len(train)*len(task.schema.features)*8)
        model,meta=task.fit(spec,train,cutoff,fixed=fixed)
        frame=task.output_frame(evaluation)
        frame["prediction"]=s.prediction(task,model,evaluation,spec)
        frame["fold"]=fold.name if fold else "deployment"
        frame["evaluation"]=stage
        meta.update(label=name,started=start.isoformat(),finished=datetime.now(timezone.utc).isoformat(),
                    dataset_sha256=selected["source_hash"],spec=spec,proof=proof,metrics=r.score(frame,task.res))
        r.write_json(path/"metadata.json",meta)
        frame.to_csv(path/"predictions.csv",index=False)
        pd.DataFrame([{"horizon":h,**r.score(part,task.res)} for h,part in frame.groupby("horizon")]).to_csv(
            path/"grouped_metrics.csv",index=False)
        joblib.dump(model,path/"pipeline.joblib")
        atomic_json(path/"fold_result.json",{"run_id":journal.key,"verified":True})
        journal.complete(path)
        return frame,meta,path
    except Exception as exc:
        journal.write("FAILED",attempt=path.name,error=repr(exc))
        raise


def train():
    ROOT.mkdir(exist_ok=True)
    start=ROOT/"started.txt"
    if not start.exists():
        start.write_text(datetime.now(timezone.utc).isoformat(),encoding="utf-8")
    configure()
    with serial_lock(ROOT):
        count=protection()
        tables=merge_inputs()
        item=next(x for x in r.read(r.INPUT/"adapter/final_manifest.json")["tasks"]
                  if x["resolution"]=="monthly" and x["target_type"]=="minimum")
        task=r.Task(item)
        template=decision_template(task,tables)
        rows,_=fx.development(task,template,tables)
        comparisons=[row|{"reference":"E0","model":SCOPE if row["model"]=="E-FX" else row["model"]} for row in rows]
        fresh=combo.entries(r.RESULT,TAG,{"cv","validation"})
        for ref in ("E-FX","E3","E-COST"):
            old=combo.entries(old_root(ref),TAG,{"cv","validation"})
            for stage,cutoff in (("cv",task.development),("validation",task.selection)):
                keys=[key for key in old if key[0]==stage]
                for key in keys:
                    a,b=(r.read(folder/"metadata.json") for folder in (old[key],fresh[key]))
                    assert a["training_n"]==b["training_n"] and a["fit_cutoff"]==b["fit_cutoff"] and a["spec"]==b["spec"]
                out,_,_=fx.scored(task,stage,combo.preds([old[key] for key in keys],cutoff),
                                  combo.preds([fresh[key] for key in keys],cutoff))
                comparisons.extend(row|{"reference":ref,"model":{"E0":ref,"E-FX":SCOPE}.get(row["model"],row["model"])} for row in out)
        r.csv("gelistirme",comparisons)
        selected=choose(task,template,comparisons)
        r.log(f"E-ALL karar kaydı sabitlendi. Referans {selected['best_reference']}. Deployment {selected['development_decision']}.")
        task=r.Task(item)
        task.load()
        fx.attach(task,tables)
        fixed=selected["fixed_iterations"][selected["candidate"]]
        packages=[]
        stages=[("evaluation",task.test,"final_test")]
        if selected["development_decision"]:
            stages.append(("deployment",None,"deployment"))
        e0=next(x["packages"] for x in r.read(P/"regression/models/final_e0_ml/manifest.json")["models"] if x["task"]==TAG)
        for purpose,fold,stage in stages:
            frame,meta,path=fit(task,selected,fold,stage,fixed)
            reference=r.read(P/e0[purpose]["path"]/"metadata.json")
            assert meta["training_n"]==reference["training_rows"] and meta["fit_cutoff"]==reference["fit_cutoff"]
            if fold:
                _,sample,_=split_fold(task.frame,task.schema,fold,task.policy,validated=True)
                frame.to_csv(r.REPORT/f"{TAG}_tarihsel_tahminler.csv",index=False)
            else:
                sample=task.frame.tail(512)
            bundle=combo.bundle(task,selected,purpose,path,meta,sample.head(256))
            dest=r.MODELS/purpose/TAG
            saved=r.read(dest/"metadata.json")
            saved["external_dependencies"]=["TCMB USD/EUR","TÜİK TÜFE oranları","TÜİK Tarım-GFE genel değişimleri"]
            atomic_json(dest/"metadata.json",saved)
            atomic_json(dest/"SHA256.json",{p.name:digest(p) for p in dest.iterdir() if p.is_file() and p.name!="SHA256.json"})
            bundle["manifest_sha256"]=digest(dest/"SHA256.json")
            packages.append(bundle)
        gate=r.read(r.CONFIG/"freeze_sha256.json")
        atomic_json(r.MODELS/"manifest.json",{"scope":SCOPE,"conditional":True,"packages":packages,"freeze_sha256":digest(r.CONFIG/"freeze_sha256.json")})
        assert protection()==count
        statuses=[r.read(p) for p in r.RESULT.glob("*/status.json")]
        fits=[]
        for status in statuses:
            assert status["status"]=="COMPLETED"
            meta=r.read(r.RESULT/status["experiment_id"]/status["attempt"]/"metadata.json")
            fits.append(dict(stage=status["identity"]["stage"],fold=status["identity"]["split"],fit_id=status["experiment_id"],
                             rows=meta["training_n"],iterations=meta["early_stopping"]["iterations"],fits=meta["native_fits"],
                             started=meta["started"],finished=meta["finished"],seconds=meta["seconds"]))
        assert len(fits)==4+len(packages)
        r.csv("fit_kaydi",fits)
        atomic_json(r.REPORT/"complete.json",{"protected":count,"fits":len(fits),"native_fits":sum(x["fits"] for x in fits),
                     "e0_control_fits":0,"development_reuse":16,"evaluation_packages":len(packages),
                     "freeze":gate["frozen_at"]})
        r.log(f"E-ALL tamamlandı. {len(fits)} temel fit.")


if __name__=="__main__":
    train()
