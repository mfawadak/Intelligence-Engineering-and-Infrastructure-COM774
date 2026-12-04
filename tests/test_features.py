"""Feature tests: the transformer is fitted on train only and handles unseen data safely."""

import numpy as np

from incident_sla.features import IncidentFeatureBuilder, split_features_target


def fit_split(clean_data):
    X, y = split_features_target(clean_data)
    X_train, X_test = X.iloc[:60], X.iloc[60:]
    return IncidentFeatureBuilder().fit(X_train), X_train, X_test


def test_targets_are_not_features(clean_data):
    X, _ = split_features_target(clean_data)
    for col in ["sla_breach", "made_sla", "resolved_at", "resolution_hours", "number"]:
        assert col not in X.columns


def test_output_is_numeric_and_complete(clean_data):
    builder, X_train, X_test = fit_split(clean_data)
    for X in (X_train, X_test):
        out = builder.transform(X)
        assert list(out.columns) == builder.feature_names_
        assert out.isna().sum().sum() == 0
        assert all(np.issubdtype(t, np.number) for t in out.dtypes)


def test_unseen_categories_do_not_break_transform(clean_data):
    builder, _, X_test = fit_split(clean_data)
    X_new = X_test.copy()
    X_new["category"] = "Brand new category"
    X_new["contact_type"] = "Chat"
    X_new["assignment_group"] = "Brand new group"
    out = builder.transform(X_new)
    assert out.shape == (len(X_new), len(builder.feature_names_))
    if "category_grouped_Other" in out.columns:
        assert (out["category_grouped_Other"] == 1).all()
    assert (out.filter(like="contact_type_") == 0).all().all()


def test_scaler_fitted_on_train_only(clean_data):
    builder, X_train, _ = fit_split(clean_data)
    scaled = builder.transform(X_train)[builder.scale_cols_]
    assert np.allclose(scaled.mean(), 0, atol=1e-6)


def test_cyclical_time_features_in_range(clean_data):
    builder, X_train, _ = fit_split(clean_data)
    out = builder.transform(X_train)
    for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
        assert out[col].between(-1, 1).all()
