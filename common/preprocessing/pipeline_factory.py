"""Fit-isolated model preprocessing and feature-order validation."""
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
import numpy as np
import pandas as pd


class CheckedFloat32(TransformerMixin,BaseEstimator):
    def fit(self,X,y=None):
        return self

    def transform(self,X):
        original=np.asarray(X,dtype=float)
        reduced=original.astype(np.float32)
        if not np.allclose(original,reduced.astype(float),rtol=1e-6,atol=1e-8,equal_nan=True):
            raise ValueError("Float32 özellik dönüşümü hassasiyet sınırını aşıyor")
        return reduced


class NativeFrame(TransformerMixin,BaseEstimator):
    def __init__(self, numeric, categorical):
        self.numeric = numeric
        self.categorical = categorical

    def fit(self, X, y=None):
        return self

    def transform(self,X):
        frame = X.loc[:,list((*self.numeric,*self.categorical))].copy()
        for name in self.numeric:
            frame[name] = frame[name].astype(float)
        for name in self.categorical:
            # Prefix real categories so an actual string cannot collide with missingness.
            frame[name] = ("v:" + frame[name].astype("string")).fillna("missing:").astype(str)
        return frame


class EncodedClasses(ClassifierMixin,BaseEstimator):
    """Map a fold's observed classes to consecutive native backend labels."""
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_, encoded = np.unique(y,return_inverse=True)
        self.estimator_ = clone(self.estimator).fit(X,encoded)
        return self

    def predict(self,X):
        return self.classes_[np.asarray(self.estimator_.predict(X),dtype=int).ravel()]

    def predict_proba(self,X):
        probability = np.asarray(self.estimator_.predict_proba(X))
        expected = np.arange(len(self.classes_))
        if probability.shape[1] != len(expected) or not np.array_equal(self.estimator_.classes_,expected):
            raise ValueError("Yerel modelin olasılık sınıf sırası beklenen değerle uyuşmuyor")
        return probability


def _strings(X):
    out = X.astype("string")
    return ("v:" + out).fillna("missing:").astype(str)


def cycle(values, period, offset=0):
    if period<=0:
        raise ValueError("Döngü pozitif olmalı")
    angle = 2*np.pi*(np.asarray(values)-offset)/period
    return np.sin(angle),np.cos(angle)


def build_preprocessing_pipeline(task_type,model_name,feature_schema,config=None):
    from sklearn.preprocessing import FunctionTransformer
    config = config or {}
    numeric,categorical = list(feature_schema.numeric),list(feature_schema.categorical)
    if model_name == "catboost":
        if config.get("numeric_float32"):
            raise ValueError("CatBoost native çerçevesinde float32 ayarı kullanılmaz")
        return NativeFrame(feature_schema.numeric,feature_schema.categorical)
    linear = model_name in {"linear","logistic"}
    tree_classes = {
        ("regression","random_forest"):RandomForestRegressor, ("classification","random_forest"):RandomForestClassifier,
        ("regression","extra_trees"):ExtraTreesRegressor, ("classification","extra_trees"):ExtraTreesClassifier,
    }
    tree = tree_classes.get((task_type,model_name))
    native = tree is not None and tree().__sklearn_tags__().input_tags.allow_nan
    # Sparse XGBoost interprets absent numeric zeros as missing. Native sklearn
    # NaNs are kept dense as its sparse tree path has different guarantees.
    sparse = bool(config.get("sparse",True)) and model_name != "xgboost" and not native
    steps = [("checked_float32",CheckedFloat32())] if config.get("numeric_float32") else []
    if linear or (tree is not None and not native):
        steps.append(("imputer",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)))
    if linear and config.get("scale_numeric",model_name=="logistic"):
        steps.append(("scaler",StandardScaler()))
    transformers = []
    if numeric:
        transformers.append(("numeric",Pipeline(steps) if steps else "passthrough",numeric))
    if categorical:
        categorical_steps = Pipeline([
            ("missing",FunctionTransformer(_strings,feature_names_out="one-to-one")),
            ("encoder",OneHotEncoder(handle_unknown="ignore",sparse_output=sparse)),
        ])
        transformers.append(("categorical",categorical_steps,categorical))
    return ColumnTransformer(transformers,sparse_threshold=1.0 if sparse else 0.0)


def validate_training_features(X):
    empty = X.columns[X.isna().all()].tolist()
    if empty:
        raise ValueError(f"Eğitimde tümü eksik sütunlar: {empty}")
