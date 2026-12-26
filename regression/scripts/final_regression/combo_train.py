"""Serial, checkpointed conditional E3 and E-COST regressions."""
from datetime import datetime, timezone
import gc
from pathlib import Path
import shutil
import sys
import traceback

import joblib
import numpy as np
import pandas as pd

import combo_audit as audit
import final_e0_ml as pure
import finish
import fx_train as fx
import run as r
import study as s
from common.splitting.temporal import split_fold
from common.training.artifacts import digest
from common.training.checkpoints import Journal, atomic_json, serial_lock
from v3_system import ForecastSystem

ROOT = audit.ROOT
P = r.PROJECT
BRANCHES = {"E3":"external_e3","E-COST":"external_cost"}
ARCHIVE = P/"regression/results/external_fx"
FX_REPORT = P/"reports/external_fx"
E0_MODEL = P/"regression/models/final_e0_ml"
KEYSTAGES = ("cv", "validation", "final_test", "deployment")


def configure(name):
    fx.ROOT = ROOT/BRANCHES[name]
    fx.configure()


def verify_protected():
    path = ROOT/"protected.json"
    if not path.exists():
        files = r.read(P/"configs/regression_v3/protected.json")
        for root in (P/"configs", P/"reports/final_e0_ml", FX_REPORT, P/"regression/models/final_e0_ml",
                     P/"regression/models/external_fx", P/"regression/models/regression_v3",
                     P/"regression/results/external_fx", P/"reports/regression_v3",
                     P/"data/regression/burak_17_1/source"):
            for file in root.rglob("*"):
                if file.is_file():
                    files[str(file)] = digest(file)
        for file in (P/"data/common/hal_fiyatlari_clean.csv", audit.ZIP):
            files[str(file)] = digest(file)
        atomic_json(path, files)
    saved = r.read(path)
    for file, expected in saved.items():
        assert digest(file) == expected,file
    return len(saved)


def input_tables(name):
    checked = r.read(ROOT/"bagimsiz_denetim.json")["branches"][name]
    if checked["status"] != "conditional_pass":
        raise ValueError(checked)
    tables = {}
    for entry in checked["checks"]:
        res = entry["resolution"]
        path = fx.ROOT/"inputs"/f"{res}.parquet"
        frame = pd.read_parquet(path)
        assert frame.index.is_unique and len(frame) == entry["rows"]
        assert frame.columns.tolist() == entry["fields"]
        tables[res] = (list(frame.columns), frame, path)
    return tables, checked


def define(tasks, name, tables):
    old_freeze = r.read(fx.BASE/"freeze_sha256.json")["choices"]
    definitions, allow = {}, {}
    for task in tasks:
        src = fx.BASE/f"{task.tag}.json"
        assert digest(src) == old_freeze[src.name]
        e0 = r.read(src)
        recipe = e0["candidate"]
        spec = dict(e0["specs"][recipe])
        if task.res == "monthly":
            spec["n_jobs"] = spec.pop("jobs")
            spec["ratios"] = []
            del spec["name"], spec["stage"]
        fields, frame, file = tables[task.res]
        label = f"{name}-{recipe}"
        assert set(fields).isdisjoint(e0["feature_order"])
        assert list(task.schema.features)+[row[0] for row in spec["ratios"]] == e0["feature_order"]
        definitions[task.tag] = dict(tag=task.tag, candidate=label, source_e0=e0, specs={label:spec},
                                     fixed_iterations={label:e0["fixed_iterations"][recipe]}, scope=name,
                                     rule=s.rep(label), source_hash=e0["source_hash"], conditional=True,
                                     availability=audit.POLICY[name], data_input_sha256=digest(file),
                                     source_audit_sha256=digest(ROOT/"bagimsiz_denetim.json"))
        allow[task.tag] = dict(label=label, external_features={col:str(frame[col].dtype) for col in fields},
                              columns=list(task.schema.features)+fields+[row[0] for row in spec["ratios"]],
                              base_features=e0["feature_order"], input_sha256=digest(file))
    seal(r.CONFIG/"feature_allowlist.json",allow)
    for tag, value in definitions.items():
        seal(r.CONFIG/f"{tag}_tarif.json",value)
    return definitions


def seal(path,value):
    if path.exists():
        assert r.read(path) == value, path
    else:
        atomic_json(path,value)


def entries(root, tag, allowed):
    result = {}
    for file in root.glob("*/status.json"):
        state = r.read(file)
        key = state["identity"]
        if key["tag"] == tag and key["stage"] in allowed and state["status"] == "COMPLETED":
            saved = Journal(root,key).completed()
            assert saved is not None, file
            result[(key["stage"],key["split"])] = saved
    return result


def preds(paths, cutoff=None):
    return r.rowset(pd.concat([pd.read_csv(p/"predictions.csv", dtype={"series_id":"string"}) for p in paths]),cutoff)


def match_fx(task, development_rows):
    old = entries(ARCHIVE,task.tag,{"cv","validation"})
    new = entries(r.RESULT,task.tag,{"cv","validation"})
    assert set(old)==set(new) and len(old)==4
    rows = []
    for stage, cutoff in (("cv", task.development),("validation",task.selection)):
        before, after = [], []
        for group, f in old.items():
            if group[0] != stage:
                continue
            g = new[group]
            original, current = r.read(f/"metadata.json"), r.read(g/"metadata.json")
            assert original["training_n"]==current["training_n"] and original["fit_cutoff"]==current["fit_cutoff"]
            assert original["spec"]==current["spec"] and original["dataset_sha256"]==current["dataset_sha256"]
            before.append(f)
            after.append(g)
        scores,_,_ = fx.scored(task,stage,preds(before,cutoff),preds(after,cutoff))
        for row in scores:
            rows.append(row|{"model":{"E0":"E-FX","E-FX":"E3"}.get(row["model"],row["model"]),"reference":"E-FX"})
    return development_rows + rows


def decision(task, name, definitions, rows):
    data = pd.DataFrame(rows)
    facts = {}
    for ref in (["E0","E-FX"] if name=="E3" else ["E0"]):
        pair = data.loc[data.scope.eq("ikili ortak") & data.reference.eq(ref)].pivot(
            index="stage",columns="model",values="primary")
        gains=100*(pair[ref]-pair[name])/pair[ref]
        facts[ref] = dict(cv=float(gains["cv"]),validation=float(gains["validation"]),
                          passed=bool(gains["validation"]>1 and gains["cv"]>=-1))
    result = definitions[task.tag] | {"development_gains":facts,
                                     "development_decision":all(row["passed"] for row in facts.values()),
                                     "decision_policy":"Ana doğrulamada >%1 iyileşme ve CV gerilemesi en çok %1; E3 için E0 ve E-FX.",
                                     "allowlist_sha256":digest(r.CONFIG/"feature_allowlist.json")}
    seal(r.CONFIG/f"{task.tag}.json",result)


def development(name,items,tables,definitions):
    for item in items:
        task=r.Task(item)
        path=r.REPORT/f"{task.tag}_gelistirme.csv"
        if path.exists() and (r.CONFIG/f"{task.tag}.json").exists():
            assert len(entries(r.RESULT,task.tag,{"cv","validation"}))==4
            continue
        rows,_ = fx.development(task,definitions[task.tag],tables)
        rows=[row|{"model":name if row["model"]=="E-FX" else row["model"],"reference":"E0"} for row in rows]
        if name=="E3":
            rows=match_fx(task,rows)
        decision(task,name,definitions,rows)
        pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8-sig")
        r.log(f"{name} · {task.tag} geliştirme karşılaştırması tamamlandı.")
        del task
        gc.collect()
    choices={f"{task.tag}.json":digest(r.CONFIG/f"{task.tag}.json") for task in map(r.Task,items)}
    gate=r.CONFIG/"freeze_sha256.json"
    if not gate.exists():
        atomic_json(gate,{"choices":choices,"calibration":{"feature_allowlist.json":digest(r.CONFIG/"feature_allowlist.json")},
                          "frozen_at":datetime.now(timezone.utc).isoformat()})
    assert r.read(gate)["choices"]==choices


def bundle(task,selected,purpose,path,meta,sample):
    label=selected["candidate"]
    model=joblib.load(path/"pipeline.joblib")
    spec=selected["specs"][label]
    wrapper=ForecastSystem(s.rep(label),{label:(model,spec|{"features":list(model.feature_order)})},
                           list(task.schema.features),task.item["deployment"]["last_known_source_date"],
                           {"baseline_reference":task.base,"baseline_seasonal":task.seasonal},
                           task.frame[task.schema.series].dropna().unique())
    out=finish.package(task,selected,purpose,wrapper,{label:meta},sample)
    dest=Path(out["folder"])
    data=r.read(dest/"metadata.json")
    paper=r.read(r.CONFIG/"feature_allowlist.json")[task.tag]
    assert list(model.feature_order)==paper["columns"]
    data.update(model_version=f'{selected["scope"]}-{task.tag}',conditional_historical_availability=True,
                production_active=False,availability=selected["availability"],data_version="burak-17.1 + dis-etken-19",
                external_dependencies=["TCMB USD/EUR","EPDK EBİS Motorin"] if selected["scope"]=="E3"
                else ["TÜİK TÜFE oranları","TÜİK Tarım-GFE genel değişimleri"],
                caveat="Gecikmeler varsayımsal. İlk yayın, yürürlük ve revizyon dizisi eksik.")
    atomic_json(dest/"metadata.json",data)
    atomic_json(dest/"external_allowlist.json",paper)
    atomic_json(dest/"SHA256.json",{f.name:digest(f) for f in dest.iterdir() if f.is_file() and f.name!="SHA256.json"})
    assert pure.reload_package(dest)==out["sha256"]
    return out|{"folder":str(P/"regression/models"/BRANCHES[selected["scope"]]/purpose/task.tag),
                "manifest_sha256":digest(dest/"SHA256.json"),"conditional":True}


def history(name,items,tables):
    out=[]
    e0_models={a["task"]:a["packages"] for a in r.read(E0_MODEL/"manifest.json")["models"]}
    active=r.read(r.CONFIG/"freeze_sha256.json")
    assert active["calibration"]["feature_allowlist.json"] == digest(r.CONFIG/"feature_allowlist.json")
    for item in items:
        task=r.Task(item)
        selected=r.read(r.CONFIG/f"{task.tag}.json")
        label=selected["candidate"]
        settings=selected["specs"][label]
        fixed=selected["fixed_iterations"][label]
        task.load()
        fx.attach(task,tables)
        assert selected["data_input_sha256"]==digest(tables[task.res][2])
        written=[]
        for purpose,fold,stage in (("evaluation",task.test,"final_test"),("deployment",None,"deployment")):
            if fold is None and not selected["development_decision"]:
                continue
            data, meta, path=s.experiment(task,label,settings,fold,stage,fixed=fixed)
            parent=r.read(P/e0_models[task.tag][purpose]["path"]/"metadata.json")
            component=next(iter(parent["components"].values())) if "components" in parent else parent
            assert meta["training_n"] == component.get("training_n",component.get("training_rows"))
            assert meta["fit_cutoff"]==parent["fit_cutoff"]
            if fold is not None:
                old=r.rowset(pd.read_csv(fx.E0_REPORT/f"{task.tag}_tarihsel_tahminler.csv",dtype={"series_id":"string"}))
                current=r.rowset(data)
                assert len(old)==len(current) and current.index.difference(old.index).empty
                assert np.isfinite(current.prediction).equals(np.isfinite(old.reindex(current.index).prediction))
                _,evaluation,_=split_fold(task.frame,task.schema,task.test,task.policy,validated=True)
                sample=evaluation.head(256)
                data.to_csv(r.REPORT/f"{task.tag}_tarihsel_tahminler.csv",index=False)
            else:
                sample=task.frame.tail(512)
            written.append(bundle(task,selected,purpose,path,meta,sample))
        out.extend(written)
        atomic_json(r.MODELS/"manifest.json",{"scope":name,"packages":out,"conditional":True,
                                               "freeze_sha256":digest(r.CONFIG/"freeze_sha256.json")})
        r.log(f"{name} · {task.tag} tarihsel paket doğrulandı.")
        del task
        gc.collect()
    rows=[]
    for path in r.RESULT.glob("*/status.json"):
        state=r.read(path)
        assert state["status"]=="COMPLETED",path
        meta=r.read(path.parent/state["attempt"]/"metadata.json")
        key=state["identity"]
        rows.append(dict(task=key["tag"],stage=key["stage"],fold=key["split"],training_n=meta["training_n"],
                         fit_cutoff=meta["fit_cutoff"],native_fits=meta["native_fits"],seconds=meta["seconds"],
                         started=meta["started"],ended=meta["finished"],iterations=meta["early_stopping"]["iterations"],
                         device=meta["spec"]["device"],id=state["experiment_id"],path=str(path)))
    report=pd.DataFrame(rows)
    report.to_csv(r.REPORT/"fit_kaydi.csv",index=False,encoding="utf-8-sig")
    counts=report.stage.value_counts().to_dict()
    assert all(counts[key]==n for key,n in (("cv",18),("validation",6),("final_test",6)))
    atomic_json(r.REPORT/"complete.json",{"stages":counts,"native_fits":int(report.native_fits.sum()),
                                           "reloaded":len(out),"control_fits":0})


def main():
    with serial_lock(ROOT):
        protection=verify_protected()
        inputs=r.read(r.INPUT/"adapter/final_manifest.json")["tasks"]
        inputs.sort(key=lambda x:(x["resolution"],x["target_type"])!=("daily","maximum"))
        states={}
        passed=[]
        requested=[name for name in BRANCHES if len(sys.argv)==1 or name in sys.argv[1:]]
        for name in requested:
            configure(name)
            try:
                tables,_=input_tables(name)
                defs=define([r.Task(item) for item in inputs],name,tables)
                development(name,inputs,tables,defs)
                passed.append(name)
                states[name]={"development":"complete"}
            except Exception as exc:
                traceback.print_exc()
                states[name]={"development":"blocked","error":repr(exc)}
            atomic_json(ROOT/"progress.json",states)
        for name in passed:
            configure(name)
            try:
                tables,_=input_tables(name)
                history(name,inputs,tables)
                states[name]["history"]="complete"
            except Exception as exc:
                traceback.print_exc()
                states[name].update(history="blocked",error=repr(exc))
            atomic_json(ROOT/"progress.json",states)
        assert verify_protected()==protection
        atomic_json(ROOT/"run_complete.json",{"states":states,"protected":protection,
                     "seconds": (datetime.now(timezone.utc)-datetime.fromisoformat((ROOT/"started.txt").read_text())).total_seconds()})
        if any(value.get("history")!="complete" for value in states.values()):
            sys.exit(2)


if __name__ == "__main__":
    main()
