"""Model tests: every model type trains end to end and the quality gate behaves correctly."""

import pytest

from incident_sla.evaluate import compute_metrics, quality_gate
from incident_sla.features import split_features_target
from incident_sla.train import MODEL_TYPES, build_model


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_every_model_type_trains_and_predicts(clean_data, model_type):
    X, y = split_features_target(clean_data)
    model = build_model(model_type, max_iter=20, n_estimators=10).fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_unknown_model_type_rejected():
    with pytest.raises(ValueError):
        build_model("not_a_model")


def test_metrics_perfect_predictions():
    y = [0, 1, 1, 0]
    m = compute_metrics(y, y, [0.1, 0.9, 0.8, 0.2])
    assert m["accuracy"] == m["f1"] == m["roc_auc"] == 1.0


GOOD = {"roc_auc": 0.92, "f1": 0.80, "accuracy": 0.84}


def test_gate_passes_good_model():
    assert quality_gate(GOOD, baseline_accuracy=0.59, min_roc_auc=0.88, min_f1=0.75)["passed"]


@pytest.mark.parametrize("metrics", [
    {**GOOD, "roc_auc": 0.85},
    {**GOOD, "f1": 0.70},
    {**GOOD, "accuracy": 0.55},
])
def test_gate_blocks_weak_model(metrics):
    assert not quality_gate(metrics, baseline_accuracy=0.59, min_roc_auc=0.88, min_f1=0.75)["passed"]
