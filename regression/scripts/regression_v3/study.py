"""Checkpointed V3 development work using the archived V1/V2 fold contracts."""
from datetime import datetime,timezone
from hashlib import sha256
import json
from time import monotonic

import joblib
import numpy as np
import pandas as pd

from common.splitting.temporal import day, split_fold
from common.training.artifacts import digest, write_json
from common.training.checkpoints import Journal, atomic_json
from common.training.early_stopping import ITERATIONS
from common.training.hyperparameters import profiles
from common.training.selection import primary_metrics
from common.utils.training_resources import check_budget, snapshot
import run as r
from v3_system import derived_ratios


CLAIMED = []
GRID = (0.,.25,.5,.75,1.)


def rep(name):
    return {"kind":"model","label":name}


def base(name):
    return {"kind":"baseline","label":name,"column":r.CHANNEL[name]}


def mix(left,right,weight,label):
    if weight==1:
        return left
    if weight==0:
        return right
    return {"kind":"blend","label":label,"left":left,"right":right,"weight":weight}


def fallback(primary,v1):
    return {"kind":"fallback","label":primary["label"]+"+V1 yedek","primary":primary,"backup":rep(v1)}


def finite(a):
    return np.isfinite(a.actual) & np.isfinite(a.prediction)


def aligned(base, frame):
    missing=frame.index.difference(base.index)
    assert len(missing)==0
    expected=base.actual.reindex(frame.index)
    np.testing.assert_allclose(expected,frame.actual,rtol=1e-9,atol=1e-9)
    return frame.prediction.reindex(base.index)


def from_rule(rule, base_frame, frames):
    kind=rule["kind"]
    if kind=="model":
        return aligned(base_frame,frames[rule["label"]])
    if kind=="baseline":
        return base_frame[rule["column"]]
    if kind=="blend":
        a,b=(from_rule(rule[k],base_frame,frames) for k in ("left","right"))
        return a*rule["weight"]+b*(1-rule["weight"])
    if kind=="fallback":
        a,b=(from_rule(rule[k],base_frame,frames) for k in ("primary","backup"))
        return a.where(np.isfinite(a),b)
    raise ValueError(kind)


def anchors(task,a,b):
    if isinstance(a,dict):
        a=task.cv[task.v1].assign(prediction=task.cv[task.v1][a["column"]]) if a["kind"]=="baseline" else task.cv[a["label"]]
    if isinstance(b,dict):
        b=task.cv[task.v1].assign(prediction=task.cv[task.v1][b["column"]]) if b["kind"]=="baseline" else task.cv[b["label"]]
    return r.common(a,b)


def same_score(task, a,b):
    x,y=r.common(a,b)
    assert len(x) and x.index.get_level_values("fold").nunique()==a.index.get_level_values("fold").nunique()
    return r.score(x,task.res),r.score(y,task.res)


def comparable_ranking(task, names, frames, incumbent):
    """Use a shared cohort for ordering; measure coverage and score with fallback separately."""
    indexed=frames[incumbent]
    common=indexed.loc[finite(indexed)].index
    for name in names:
        common=common.intersection(frames[name].loc[finite(frames[name])].index,sort=False)
    if not len(common):
        raise ValueError("Ortak aday örneği yok")
    scores={}
    folds=len(indexed.index.unique("fold"))
    for name in names:
        frame=frames[name].loc[common]
        n_h=frame.reset_index().groupby("fold").horizon.nunique()
        if len(n_h)!=folds or not n_h.eq(r.MAX_H[task.res]).all():
            raise ValueError(f"{task.tag}: ortak aday kapsamında fold/vade kaybı var")
        scores[name]=r.score(frame,task.res)
    ranked=sorted(scores,key=lambda n:scores[n]["primary"])
    return ranked,scores


def archive_ensemble(task):
    old=task.cv[task.v1]
    names=list(task.cv)
    ranked,_=comparable_ranking(task,names,task.cv,task.v1)
    boost=next(n for n in ranked if task.spec[n]["algorithm"]!="linear")
    top=ranked[0]
    other=next(n for n in ranked[1:] if task.spec[n]["algorithm"]!=task.spec[top]["algorithm"])
    pairs=[("Linear + boosting",rep("V1-linear"),rep(boost)),
           ("İki ML",rep(top),rep(other)),
           ("ML + Naive",rep(top),base("Naive")),("ML + Seasonal Naive",rep(top),base("Seasonal Naive"))]
    curves,solutions=[],{}
    for family,left,right in pairs:
        a,b=anchors(task,left,right)
        for w in GRID:
            blend=a.assign(prediction=w*a.prediction+(1-w)*b.prediction)
            curves.append(dict(task=task.tag,family=family,left=left["label"],right=right["label"],
                               convention="fixed_grid",weight=w,**r.score(blend,task.res)))
        forward=[]
        for index,fold in enumerate(task.folds):
            earlier=a.index.get_level_values("fold").isin([f.name for f in task.folds[:index]])
            earlier &= pd.to_datetime(a.target_available_at).le(day(fold.cutoff))
            best=.5
            if earlier.any():
                opt={}
                for w in GRID:
                    x=a.loc[earlier].assign(prediction=w*a.prediction.loc[earlier]+(1-w)*b.prediction.loc[earlier])
                    opt[w]=r.score(x,task.res)["primary"]
                if all(np.isfinite(list(opt.values()))):
                    best=min(opt,key=opt.get)
            is_fold=a.index.get_level_values("fold")==fold.name
            frame=a.loc[is_fold].assign(prediction=best*a.prediction.loc[is_fold]+(1-best)*b.prediction.loc[is_fold])
            curves.append(dict(task=task.tag,family=family,left=left["label"],right=right["label"],
                               convention="chronological_weight",fold=fold.name,weight=best,**r.score(frame,task.res)))
            forward.append(frame)
        chosen=min((x for x in curves if x["family"]==family and x["convention"]=="fixed_grid"),
                   key=lambda x:x["primary"])
        node=mix(left,right,chosen["weight"],family)
        node=node|{"selection_family":family}
        solutions[family]=(node,pd.concat(forward))
    r.csv(f"{task.tag}_ensemble",curves)
    return solutions


def prediction(task,model,evaluation, spec):
    ref=spec["reference"]
    box=derived_ratios(evaluation.copy(deep=False),spec["ratios"])
    keep=[*model.feature_order,*([ref] if ref else [])]
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=spec["n_jobs"]):
        return model.predict(box.loc[:,keep])


def experiment(task,label,spec,fold,stage="cv",*,fixed=None):
    key=dict(version="v3-e0-1",tag=task.tag,stage=stage,split=fold.name if fold else "deployment",
             data=task.group["dataset_sha256"],spec=spec,fixed=fixed)
    journal=Journal(r.RESULT,key)
    path=journal.completed()
    reused=path is not None
    if not path:
        prior=r.read(journal.status) if journal.status.exists() else {}
        if prior.get("status")=="FAILED":
            raise RuntimeError(prior.get("error","İma başarısız"))
        if stage in {"final_test","deployment"}:
            gate=r.read(r.CONFIG/"freeze_sha256.json")
            assert len(gate["choices"])==6
            for name,sha in (gate["choices"]|gate["calibration"]).items():
                assert digest(r.CONFIG/name)==sha
            selected=r.read(r.CONFIG/f"{task.tag}.json")
            assert label in selected["specs"] and selected["specs"][label]==spec
        logtime=datetime.now(timezone.utc).isoformat()
        r.log(f"{stage} {task.tag} {label} {fold.name if fold else ''}")
        attempt=journal.start()
        attempt.mkdir()
        try:
            if fold:
                train,evaluation,proof=split_fold(task.frame,task.schema,fold,task.policy,validated=True)
                cutoff=fold.cutoff
            else:
                deploy=task.item["deployment"]
                cutoff=deploy["model_fit_cutoff"]
                schema=task.schema
                train=application_training_rows(task.frame.loc[task.frame[schema.end].le(deploy["last_known_source_date"])],
                                                schema,day(cutoff),task.policy)
                evaluation=train.tail(3000)
                proof={"forecast_origin":deploy["forecast_origin"],"source_end":deploy["last_known_source_date"]}
            if stage=="pilot":
                train=train.tail(12000)
                evaluation=evaluation.head(5000)
            else:
                measured=snapshot(r.OUTPUT,gpu=spec["device"]!="cpu")
                check_budget(measured,profiles()["resources"],spec["device"],
                             estimated_dense_bytes=len(train)*max(1,len(task.schema.features))*8)
            model,meta=task.fit(spec,train,cutoff,fixed=fixed,pilot=stage=="pilot")
            frame=task.output_frame(evaluation)
            frame["prediction"]=prediction(task,model,evaluation,spec)
            frame["fold"]=fold.name if fold else "deployment"
            frame["evaluation"]=stage
            if not np.isfinite(frame.prediction).any():
                raise ValueError("Hiç geçerli fiyat tahmini yok")
            meta.update(started=logtime,finished=datetime.now(timezone.utc).isoformat(),spec=spec,label=label,
                        metrics=r.score(frame,task.res),schema=r.asdict(task.schema),proof=proof,
                        dataset_sha256=task.group["dataset_sha256"],versions=r.versions())
            write_json(attempt/"metadata.json",meta)
            frame.to_csv(attempt/"predictions.csv",index=False)
            pd.DataFrame([{"horizon":int(h),**r.score(sub,task.res if task.res!="daily" else "monthly")}
                          for h,sub in frame.groupby("horizon")]).to_csv(attempt/"grouped_metrics.csv",index=False)
            if stage in {"final_test","deployment"}:
                joblib.dump(model,attempt/"pipeline.joblib")
            atomic_json(attempt/"fold_result.json",{"run_id":journal.key,"verified":True})
            journal.complete(attempt)
            path=attempt
        except Exception as exc:
            journal.write("FAILED",attempt=attempt.name,error=str(exc),started=logtime,
                          finished=datetime.now(timezone.utc).isoformat(),label=label)
            raise
    meta=r.read(path/"metadata.json")
    CLAIMED.append(dict(tag=task.tag,label=label,stage=stage,fold=key["split"],id=journal.key,
                        status="checkpoint" if reused else "completed"))
    data=pd.read_csv(path/"predictions.csv",dtype={"series_id":"string"})
    return data,meta,path


def run_cv(task,name,spec):
    values=[]
    try:
        for fold in task.folds:
            values.append(experiment(task,name,spec,fold))
    except (RuntimeError,ValueError,MemoryError,ArithmeticError) as exc:
        r.log(f"{task.tag} {name} tamamlanamadı: {exc}")
        return False
    task.spec[name]=spec
    task.legacy_meta[name]=[x[1] for x in values]
    task.cv[name]=r.rowset(pd.concat([x[0] for x in values],ignore_index=True),task.development)
    return True


def variants(task,deadline):
    if task.res=="monthly":
        return
    ref=task.base if task.res=="daily" else "_weekly_reference"
    for algo in ("lightgbm","catboost"):
        for representation,field in (("log",ref),("residual",task.base)):
            if monotonic()>deadline:
                CLAIMED.append(dict(tag=task.tag,label=f"V3.2-{algo}-{representation}",stage="cv",status="skipped-budget"))
                continue
            spec=r.fit_profile(task.item,algo,representation,field)
            run_cv(task,f"V3.2-{algo}-{representation}",spec)


def best_boost(task):
    names=[n for n,s in task.spec.items() if n in task.cv and s["algorithm"]!="linear"]
    ordered,scores=comparable_ranking(task,names,task.cv,task.v1)
    return ordered[0],scores


def features(task,deadline):
    if monotonic()>deadline:
        CLAIMED.append(dict(tag=task.tag,label="V3.3",stage="cv",status="skipped-budget"))
        return
    names=list(task.cv)
    ordered,_=comparable_ranking(task,names,task.cv,task.v1)
    baseline=ordered[0]
    spec=task.spec[baseline]|{"ratios":task.feature_experiment()}
    if run_cv(task,"V3.3-"+baseline,spec):
        a,b=same_score(task,task.cv[baseline],task.cv["V3.3-"+baseline])
        task.curves.append(dict(stage="features",base=baseline,candidate="V3.3-"+baseline,n=a["n"],
                                base_primary=a["primary"],new_primary=b["primary"]))


def space(trial,algorithm):
    common={"learning_rate":trial.suggest_float("learning_rate",.01,.10,log=True)}
    if algorithm=="catboost":
        return common|dict(depth=trial.suggest_int("depth",4,8),iterations=trial.suggest_int("iterations",300,800,step=50),
                           l2_leaf_reg=trial.suggest_float("l2_leaf_reg",1,10),
                           random_strength=trial.suggest_float("random_strength",0,2),
                           bagging_temperature=trial.suggest_float("bagging_temperature",0,2))
    depth=trial.suggest_int("max_depth",3,10 if algorithm=="lightgbm" else 8)
    common.update(max_depth=depth,n_estimators=trial.suggest_int("n_estimators",300,800,step=50),
          subsample=trial.suggest_float("subsample",.7,1.),colsample_bytree=trial.suggest_float("colsample_bytree",.7,1.),
          reg_alpha=trial.suggest_float("reg_alpha",.0001,10,log=True),reg_lambda=trial.suggest_float("reg_lambda",.001,10,log=True))
    if algorithm=="lightgbm":
        return common|dict(num_leaves=trial.suggest_int("num_leaves",7,min(63,2**depth)),
                           min_child_samples=trial.suggest_int("min_child_samples",10,100))
    return common|dict(min_child_weight=trial.suggest_int("min_child_weight",1,20),gamma=trial.suggest_float("gamma",0,5))


def tune(task,deadline):
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    base_name,_=best_boost(task)
    spec=task.spec[base_name]
    a,_=r.common(task.cv[base_name],task.cv[task.v1])
    index=a.index
    before=r.score(a,task.res)
    cache=r.CONFIG/f"{task.tag}_study.sqlite3"
    study=optuna.create_study(study_name=task.tag,direction="minimize",
        storage="sqlite:///"+cache.as_posix(),load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=42))
    proof=r.identity({"base":base_name,"spec":spec,"common":sha256(pd.util.hash_pandas_object(index).values.tobytes()).hexdigest(),
                      "objective":"tlkg_existing_primary","cutoff":task.development})
    if "objective_sha" in study.user_attrs:
        assert study.user_attrs["objective_sha"]==proof
    else:
        study.set_user_attr("objective_sha",proof)
    def objective(trial):
        start=monotonic()
        derived=spec|{"params":spec["params"]|space(trial,spec["algorithm"]),"fixed":None}
        name=f"V3.4-{spec['algorithm']}-t{trial.number+1}"
        trial.set_user_attr("spec",derived)
        trial.set_user_attr("name",name)
        if not run_cv(task,name,derived):
            raise optuna.TrialPruned("Üç tamamlanmış fold yok")
        frame=task.cv[name].reindex(index)
        if not np.isfinite(frame.prediction).all():
            raise optuna.TrialPruned("Sabit ortak kapsam eksik")
        result=r.score(frame,task.res)
        trial.set_user_attr("folds",result["folds"])
        trial.set_user_attr("n",len(index))
        trial.set_user_attr("seconds",monotonic()-start)
        return result["primary"]
    # Recover a recorded interrupted parameter set from its verified fold journals.
    for trial in study.get_trials(deepcopy=False,states=(TrialState.RUNNING,)):
        if "spec" in trial.user_attrs and "name" in trial.user_attrs:
            name=trial.user_attrs["name"]
            if run_cv(task,name,trial.user_attrs["spec"]):
                frame=task.cv[name].reindex(index)
                if np.isfinite(frame.prediction).all():
                    result=r.score(frame,task.res)
                    # Fold-level legacy checkpoints remain the source of resumed scores.
                    study.tell(trial.number,result["primary"])
                    continue
        study.tell(trial.number,state=TrialState.FAIL)
    for trial in study.get_trials(deepcopy=False,states=(TrialState.COMPLETE,)):
        if trial.user_attrs["name"] not in task.cv:
            run_cv(task,trial.user_attrs["name"],trial.user_attrs["spec"])
    budget=10 if task.res=="monthly" else 3
    for _ in range(max(0,budget-len(study.trials))):
        if monotonic()>deadline:
            break
        study.optimize(objective,n_trials=1)
    rows=[dict(task=task.tag,trial=t.number+1,state=t.state.name,objective=t.value,
               parameters=json.dumps(t.params),**{k:t.user_attrs.get(k) for k in ("name","folds","n","seconds")})
          for t in study.trials]
    r.csv(f"{task.tag}_optuna",rows)
    completed=[t for t in study.trials if t.state==TrialState.COMPLETE]
    if completed:
        best=min(completed,key=lambda t:t.value)
        task.curves.append(dict(stage="optuna",base=base_name,candidate=best.user_attrs["name"],
                                n=before["n"],base_primary=before["primary"],new_primary=best.value))
