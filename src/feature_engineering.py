"""Deterministic customer features and the inference input contract."""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_complex_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

NUMERIC = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL = (
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
)
FEATURES = NUMERIC + CATEGORICAL
YES_SERVICES = ("PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies")
COUNT = "NumberOfServices"
FLAGS = ("IsNewCustomer", "HasTechSupport", "HasOnlineSecurity", "IsMonthToMonth",
         "UsesAutomaticPayment")
EXTRA = (COUNT, *FLAGS)


def validate_input(X):
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("Expected a nonempty predictor DataFrame")
    if not X.columns.is_unique or set(X) != set(FEATURES):
        raise ValueError(f"Missing {set(FEATURES) - set(X)}, unexpected {set(X) - set(FEATURES)} "
                         "or duplicate predictor names")
    if X.isna().any().any():
        raise ValueError("Missing predictor values")
    for name in NUMERIC:
        col = X[name]
        if (not is_numeric_dtype(col) or is_bool_dtype(col) or is_complex_dtype(col)
                or not np.isfinite(col).all() or (col < 0).any()):
            raise ValueError(f"Expected finite nonnegative numbers in {name}")
    if X.tenure.mod(1).any():
        raise ValueError("Expected whole months in tenure")
    for name in CATEGORICAL:
        values = X[name].unique()
        if name == "SeniorCitizen":
            if not all(type(v) is int or isinstance(v, np.integer) for v in values) or not X[name].isin([0, 1]).all():
                raise ValueError("SeniorCitizen requires integer codes 0 and 1")
        elif not all(isinstance(v, str) and v and v.strip() == v for v in values):
            raise ValueError(f"Expected nonempty trimmed text in {name}")


class CustomerFeatures(TransformerMixin, BaseEstimator):
    """Validate raw predictors and optionally append six fixed candidates."""

    def __init__(self, engineered=False):
        self.engineered = engineered

    def fit(self, X, y=None):
        validate_input(X)
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = len(X.columns)
        return self

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.array(FEATURES + (EXTRA if self.engineered else ()), dtype=object)

    def transform(self, X):
        check_is_fitted(self)
        validate_input(X)
        out = X.loc[:, list(FEATURES)].copy()
        out["SeniorCitizen"] = pd.Categorical(X.SeniorCitizen, categories=[0, 1])
        if self.engineered:
            active = X[list(YES_SERVICES)].eq("Yes").sum(axis=1)
            out[COUNT] = active + X.InternetService.isin(["DSL", "Fiber optic"])
            out["IsNewCustomer"] = X.tenure.le(6).astype(int)
            out["HasTechSupport"] = X.TechSupport.eq("Yes").astype(int)
            out["HasOnlineSecurity"] = X.OnlineSecurity.eq("Yes").astype(int)
            out["IsMonthToMonth"] = X.Contract.eq("Month-to-month").astype(int)
            out["UsesAutomaticPayment"] = X.PaymentMethod.isin(
                ["Bank transfer (automatic)", "Credit card (automatic)"]).astype(int)
        return out
