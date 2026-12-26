"""E0 estimators, archived baselines, blends and V1 coverage fallback."""
import numpy as np
import pandas as pd
from v2_model import reference_values


def reference_inputs(frame, *, resolution, target, monthly_history=None):
    """Create the required known-price inputs from the existing feature contract."""
    X=frame.copy(deep=False)
    side={"minimum":"min","maximum":"max"}[target]
    recent=f"adapter_baseline_recent_{side}"
    if resolution=="daily":
        X[recent]=X[f"last_{side}_price"]
    elif resolution=="weekly":
        X[recent]=X[f"{side}_rolling_mean_7d"]
        X["_weekly_reference"]=X[recent].where(X["record_count_7d"].ge(4))
    elif resolution=="monthly" and monthly_history is not None:
        for name in (recent,f"adapter_baseline_seasonal_{side}","_monthly_reference"):
            X[name]=reference_values(X,monthly_history,target,name)
    elif resolution!="monthly":
        raise ValueError("Geçersiz fiyat çözünürlüğü")
    return X


def derived_ratios(frame, definitions):
    for name, numerator, denominator, log in definitions:
        top = frame[numerator].to_numpy(dtype=float)
        bottom = frame[denominator].to_numpy(dtype=float)
        out = np.full(len(frame), np.nan)
        good = np.isfinite(top) & np.isfinite(bottom) & (bottom > 0) & (top > 0 if log else top >= 0)
        np.divide(top, bottom, out=out, where=good)
        if log:
            np.log(out, out=out, where=good)
        if np.isinf(out).any():
            raise ValueError("Göreli özellikte sonsuz değer")
        frame[name] = out
    return frame


class ForecastSystem:
    def __init__(self, rule, models, feature_order, observed_until, references, supported_series):
        self.rule = rule
        self.models = models
        self.feature_order = feature_order
        self.observed_until = observed_until
        self.references = references
        self.supported_series = frozenset(supported_series)

    def predict_with_trace(self, X):
        X = X.copy(deep=False)
        cache = {}

        def evaluate(node):
            if node["kind"] == "blend":
                a, source = evaluate(node["left"])
                b, other_source = evaluate(node["right"])
                weight = node["weight"]
                if weight in (0,1):
                    return (a,source) if weight == 1 else (b,other_source)
                return weight*a+(1-weight)*b,np.full(len(X),node["label"],dtype=object)
            if node["kind"] == "fallback":
                a, source = evaluate(node["primary"])
                if np.isfinite(a).all():
                    return a,source
                b, backup_source = evaluate(node["backup"])
                return np.where(np.isfinite(a),a,b),np.where(np.isfinite(a),source,backup_source)
            name = node["label"]
            if name not in cache:
                if node["kind"] == "baseline":
                    values = X[self.references[node["column"]]].to_numpy(dtype=float)
                else:
                    model, spec = self.models[name]
                    features = derived_ratios(X, spec.get("ratios", []))
                    scope = [*spec["features"], *([spec["reference"]] if spec.get("reference") else [])]
                    values = model.predict(features.loc[:,scope])
                cache[name] = values, np.full(len(X),name,dtype=object)
            return cache[name]

        values, identifiers = evaluate(self.rule)
        return values,np.where(np.isfinite(values),identifiers,"unavailable")

    def predict(self, X):
        return self.predict_with_trace(X)[0]

    def predict_at(self, X, *, origin, latest_data_date, resolution):
        """Serve only a forecast origin supported by an explicit source snapshot."""
        origin, latest = pd.Timestamp(origin), pd.Timestamp(latest_data_date)
        if origin.tz is not None or latest.tz is not None or origin.normalize()!=origin or latest.normalize()!=latest:
            raise ValueError("İstanbul takvim günü gerekir")
        if resolution not in {"daily","weekly","monthly"} or (resolution=="monthly" and origin.day!=1):
            raise ValueError("Geçersiz çözünürlük veya aylık başlangıç")
        if latest != origin - pd.Timedelta(np.timedelta64(1,"D")):
            raise ValueError("Kaynak anlık görüntüsü belirtilen tahmin başlangıcını henüz kapsamıyor")
        supported = X.series_id.isin(self.supported_series).to_numpy()
        values=np.full(len(X),np.nan)
        labels=np.full(len(X),"unsupported_series",dtype=object)
        if supported.any():
            values[supported],labels[supported]=self.predict_with_trace(X.loc[supported])
        return values,labels
