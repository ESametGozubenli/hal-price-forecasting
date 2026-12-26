"""Time-available, paired candidate evaluation and frozen selection records."""
import numpy as np
import pandas as pd

from common.evaluation.metrics import classification_metrics,matched_weekly,regression_metrics,shared_comparison
from common.splitting.temporal import day


def available_predictions(predictions,cutoff):
    if "target_available_at" not in predictions or "evaluation" not in predictions:
        raise ValueError("Model seçimi için etiket erişimi ve bölüm kökeni gerekli")
    if not predictions.evaluation.isin(["cv","validation"]).all():
        raise ValueError("Tarihsel test model seçimine giremez")
    days=pd.to_datetime(predictions.target_available_at,format="ISO8601",errors="raise")
    if days.isna().any():
        raise ValueError("Model seçimi için geçerli etiket erişim tarihi gerekli")
    return predictions.loc[days.le(day(cutoff)) & predictions.actual.notna()].copy()


def primary_metrics(frame,task,resolution):
    if task=="regression" and resolution=="daily":
        observed=frame.assign(observed=True)
        week=matched_weekly(observed,observed="observed")
        week=week.loc[week.observed_days.ge(4)]
        return regression_metrics(week.actual,week.prediction,week.series_id)["macro_mae"]
    if resolution=="daily":
        return classification_metrics(frame.actual,frame.prediction)["macro_f1"]
    scores=[]
    for _,part in frame.groupby("horizon"):
        score=(regression_metrics(part.actual,part.prediction,part.series_id)["macro_mae"] if task=="regression"
               else classification_metrics(part.actual,part.prediction)["macro_f1"])
        if np.isfinite(score):
            scores.append(score)
    return float(np.mean(scores)) if scores else np.nan


def common_scope(predictions,task,resolution,cutoff,*,return_scopes=False):
    keys=["fold","series_id","forecast_origin"] + (["horizon"] if resolution!="daily" or task=="regression" else [])
    eligible={name:available_predictions(table,cutoff).set_index(keys,verify_integrity=True)
              for name,table in predictions.items()}
    if not eligible:
        raise ValueError("Karşılaştırılabilir aday yok")
    indexes=[table.index for table in eligible.values()]
    shared=indexes[0]
    for index in indexes[1:]:
        shared=shared.intersection(index)
    if shared.empty:
        raise ValueError("Adayların ortak erişilebilir değerlendirme örneği yok")
    wanted={name:table.loc[shared].reset_index() for name,table in eligible.items()}
    truth=next(iter(wanted.values())).actual.to_numpy()
    if any(not np.array_equal(truth,table.actual) for table in wanted.values()):
        raise ValueError("Adayların ortak hedef değerleri uyuşmuyor")
    values={}
    for name,table in wanted.items():
        fold_scores=[primary_metrics(group,task,resolution) for _,group in table.groupby("fold")]
        finite=[x for x in fold_scores if np.isfinite(x)]
        if not finite:
            continue
        baseline_columns=[col for col in ("baseline_majority","baseline_reference","baseline_seasonal") if col in table]
        baseline={}
        for col in baseline_columns:
            pair=table.loc[table[col].notna()].copy()
            reference=pair.assign(prediction=pair[col])
            baseline[col]={"coverage":float(len(pair)/len(table)),
                           "model_primary":float(np.mean([primary_metrics(g,task,resolution) for _,g in pair.groupby("fold")])) if len(pair) else np.nan,
                           "baseline_primary":float(np.mean([primary_metrics(g,task,resolution) for _,g in reference.groupby("fold")])) if len(pair) else np.nan}
        distribution=table.actual.value_counts().reindex([0,1,2],fill_value=0).to_dict() if task=="classification" else {}
        values[name]={"primary":float(np.mean(finite)),"std":float(np.std(finite)),
                      "n":len(table),"folds_scored":len(finite),
                      "max_available_at":str(pd.to_datetime(table.target_available_at).max().date()),
                      "series":int(table.series_id.nunique()),"class_distribution":distribution,
                      "horizons":sorted(map(int,table.horizon.dropna().unique())) if "horizon" in table else [],
                      "baselines":baseline}
    if return_scopes:
        return values,wanted
    return values


def rank_candidates(scores,task,*,resource_tiebreak=True):
    if not scores:
        raise ValueError("Puanlanabilir model adayı yok")
    sign=1 if task=="regression" else -1
    strict=sorted(scores,key=lambda name:(sign*scores[name]["primary"],name))
    best=scores[strict[0]]["primary"]
    tolerance=abs(best)*.01 if task=="regression" else .005
    close=[name for name in strict if sign*(scores[name]["primary"]-best)<=tolerance]
    if resource_tiebreak:
        close.sort(key=lambda n:(scores[n]["std"],scores[n].get("resources",float("inf")),
                                 scores[n].get("external",False),sign*scores[n]["primary"],n))
    return close+[name for name in strict if name not in close]


def proposed_price_correction(low,high):
    minimum=np.maximum(np.asarray(low,dtype=float),0)
    maximum=np.maximum(np.asarray(high,dtype=float),0)
    a,b=np.minimum(minimum,maximum),np.maximum(minimum,maximum)
    return pd.DataFrame(dict(corrected_min=a,corrected_max=b,corrected_midpoint=(a+b)/2))


def evaluate_price_pair(frame,*,policy=None):
    """Retain raw forecasts and score an explicit correction on paired price labels."""
    from common.evaluation.metrics import price_outputs

    if not frame.evaluation.isin(["cv","validation","final_test"]).all():
        raise ValueError("Fiyat çıktısı değerlendirme bölümü bilinmiyor")
    if frame.evaluation.eq("final_test").any() and policy not in {"raw","clip_and_order"}:
        raise ValueError("Tarihsel test için fiyat düzeltme kararı önceden sabitlenmeli")
    raw=price_outputs(frame.predicted_min,frame.predicted_max).set_axis(frame.index)
    corrected=proposed_price_correction(frame.predicted_min,frame.predicted_max).set_axis(frame.index)
    observations=frame.join(raw[["predicted_midpoint","negative","inverted","nonfinite"]]).join(corrected)
    observations["actual_midpoint"]=(frame.actual_min+frame.actual_max)/2
    scores={}
    for target in ("min","max","midpoint"):
        actual=observations[f"actual_{target}"]
        scores[target]={"raw":regression_metrics(actual,observations[f"predicted_{target}"],observations.series_id),
                        "corrected":regression_metrics(actual,observations[f"corrected_{target}"],observations.series_id)}
    return observations,scores

