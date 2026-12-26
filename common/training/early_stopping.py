"""Chronological inner holdout and native early-stopping adapters."""
import math
from dataclasses import dataclass

import pandas as pd

from common.splitting.temporal import DAY,day,expected_windows
from common.data.dataset import select_features


ITERATIONS={"xgboost":"n_estimators","lightgbm":"n_estimators","catboost":"iterations"}


@dataclass
class InnerSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    cutoff: pd.Timestamp


def inner_split(outer_train,schema,policy,outer_cutoff,fraction=.1):
    if not 0<fraction<1:
        raise ValueError("İç doğrulama oranı 0–1 olmalı")
    begin,end=expected_windows(outer_train,schema,full=policy=="full")
    if outer_train.empty:
        return None
    first,last=begin.min(),end.max()
    boundary=last-(math.ceil(((last-first).days+1)*fraction)-1)*DAY
    val=outer_train.loc[begin.ge(boundary) & outer_train[schema.available].le(day(outer_cutoff))]
    if val.empty:
        return None
    cutoff=val[schema.origin].min()
    train=outer_train.loc[end.lt(boundary) & outer_train[schema.available].le(cutoff)]
    if train.empty:
        return None
    if schema.task=="classification" and set(train[schema.target])!={0,1,2}:
        return None
    return InnerSplit(train,val,cutoff)


def choose_iterations(algorithm,split,schema,preprocessor,make_model,patience,fallback):
    if split is None:
        return fallback,{"status":"unsafe_inner_split","iterations":fallback}
    X=select_features(split.train,schema)
    if X.isna().all().any():
        return fallback,{"status":"empty_inner_feature","iterations":fallback}
    y=split.train[schema.target]
    xv=select_features(split.validation,schema)
    yv=split.validation[schema.target]
    a,b=preprocessor.fit_transform(X,y),preprocessor.transform(xv)
    model=make_model()
    kwargs={"eval_set":[(b,yv)]}
    if algorithm=="xgboost":
        model.set_params(early_stopping_rounds=patience)
        kwargs["verbose"]=False
    elif algorithm=="lightgbm":
        from lightgbm import early_stopping
        kwargs={"eval_X":b,"eval_y":yv,"callbacks":[early_stopping(patience,verbose=False)]}
    else:
        kwargs["eval_set"]=(b,yv)
        kwargs["early_stopping_rounds"]=patience
        kwargs["verbose"]=False
    model.fit(a,y,**kwargs)
    if algorithm=="xgboost":
        best=model.best_iteration+1
    elif algorithm=="lightgbm":
        best=model.best_iteration_
    else:
        best=model.get_best_iteration()+1
    best=int(best) if best is not None and best>0 else fallback
    return best,dict(status="tuned_on_inner_training",iterations=best,
                     inner_cutoff=split.cutoff.date().isoformat(),inner_train_rows=len(y),inner_validation_rows=len(yv))
