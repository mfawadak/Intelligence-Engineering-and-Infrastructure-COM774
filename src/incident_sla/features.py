"""
Feature engineering as a scikit-learn transformer, fitted on the training set only.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

TARGET = "sla_breach"
NON_FEATURE_COLS = ["number", "made_sla", "resolved_at", "resolution_hours", TARGET]

FREQ_COLS = [
    "caller_id", "opened_by", "location", "subcategory", "u_symptom",
    "assignment_group", "assigned_to",
]
SEVERITY_COLS = ["impact", "urgency", "priority"]
SCALED_NUMERIC = {
    "reassignment_count", "reopen_count", "opened_month", "impact_level",
    "urgency_level", "priority_level", "severity_score",
}


def split_features_target(data: pd.DataFrame):
    """Return (X, y) from a processed train/test frame."""
    X = data.drop(columns=[c for c in NON_FEATURE_COLS if c in data.columns])
    return X, data[TARGET]


class IncidentFeatureBuilder(BaseEstimator, TransformerMixin):
    """CW1 feature engineering, fitted on training data only."""

    def __init__(self, top_categories: int = 10, correlation_threshold: float = 0.9, scale: bool = True):
        self.top_categories = top_categories
        self.correlation_threshold = correlation_threshold
        self.scale = scale

    @staticmethod
    def _time_features(X: pd.DataFrame) -> pd.DataFrame:
        opened = pd.to_datetime(X["opened_at"])
        hour, dow = opened.dt.hour, opened.dt.dayofweek
        out = pd.DataFrame(index=X.index)
        out["opened_month"] = opened.dt.month
        out["is_weekend"] = (dow >= 5).astype(int)
        out["is_business_hours"] = ((hour >= 9) & (hour < 17) & (dow < 5)).astype(int)
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
        return out

    @staticmethod
    def _severity_levels(X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {c + "_level": pd.to_numeric(X[c].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
             for c in SEVERITY_COLS},
            index=X.index,
        )

    def _build(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._time_features(X)

        levels = self._severity_levels(X).fillna(self.severity_medians_).astype(int)
        out = out.join(levels)
        out["severity_score"] = out["impact_level"] * out["urgency_level"]

        out["reassignment_count"] = X["reassignment_count"].clip(upper=self.reassignment_cap_)
        out["reopen_count"] = X["reopen_count"]
        out["was_reassigned"] = (X["reassignment_count"] > 0).astype(int)
        out["was_reopened"] = (X["reopen_count"] > 0).astype(int)
        out["knowledge"] = X["knowledge"].astype(bool).astype(int)
        out["u_priority_confirmation"] = X["u_priority_confirmation"].astype(bool).astype(int)

        for c in self.freq_cols_:
            out[c + "_freq"] = X[c].map(self.freq_maps_[c]).fillna(0.0).astype(float)

        grouped = X["category"].where(X["category"].isin(self.top_categories_), "Other")
        sources = {"category_grouped": grouped, "contact_type": X["contact_type"], "notify": X["notify"]}
        for col, levels_ in self.one_hot_levels_.items():
            for level in levels_[1:]:
                out[f"{col}_{level}"] = (sources[col] == level).astype(int)
        return out

    def fit(self, X: pd.DataFrame, y=None):
        self.severity_medians_ = self._severity_levels(X).median().to_dict()
        self.reassignment_cap_ = float(X["reassignment_count"].quantile(0.99))
        self.freq_cols_ = [c for c in FREQ_COLS if c in X.columns]
        self.freq_maps_ = {c: X[c].value_counts(normalize=True).to_dict() for c in self.freq_cols_}
        self.top_categories_ = X["category"].value_counts().nlargest(self.top_categories).index.tolist()
        grouped = X["category"].where(X["category"].isin(self.top_categories_), "Other")
        self.one_hot_levels_ = {
            "category_grouped": sorted(grouped.unique()),
            "contact_type": sorted(X["contact_type"].unique()),
            "notify": sorted(X["notify"].unique()),
        }

        built = self._build(X)

        corr = built.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        self.dropped_correlated_ = [c for c in upper.columns if (upper[c] > self.correlation_threshold).any()]
        built = built.drop(columns=self.dropped_correlated_)
        self.feature_names_ = built.columns.tolist()

        self.scale_cols_ = [c for c in self.feature_names_ if c in SCALED_NUMERIC or c.endswith("_freq")]
        self.scaler_ = StandardScaler().fit(built[self.scale_cols_]) if self.scale else None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        built = self._build(X).reindex(columns=self.feature_names_, fill_value=0)
        if self.scaler_ is not None:
            built[self.scale_cols_] = self.scaler_.transform(built[self.scale_cols_])
        return built

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)
