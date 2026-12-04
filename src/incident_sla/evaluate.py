"""
Evaluate the trained model on the test set and apply the quality gate
(ROC AUC, F1, and accuracy above the majority-class baseline).

    python -m incident_sla.evaluate --data-dir data/processed --model-dir models --output-dir reports
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from incident_sla.features import split_features_target


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def quality_gate(metrics: dict, baseline_accuracy: float, min_roc_auc: float, min_f1: float) -> dict:
    checks = {
        f"roc_auc >= {min_roc_auc}": metrics["roc_auc"] >= min_roc_auc,
        f"f1 >= {min_f1}": metrics["f1"] >= min_f1,
        f"accuracy > baseline ({baseline_accuracy:.4f})": metrics["accuracy"] > baseline_accuracy,
    }
    return {"passed": all(checks.values()), "checks": checks}


def save_plots(model, X_test, y_test, output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=["Met SLA", "Breached"], cmap="Blues", ax=axes[0])
    axes[0].set_title("Confusion matrix (test set)")
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1].set_title("ROC curve (test set)")
    fig.tight_layout()
    path = output_dir / "confusion_roc.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def evaluate(args) -> None:
    model = joblib.load(args.model_dir / "model.joblib")
    X_train, y_train = split_features_target(pd.read_csv(args.data_dir / "train.csv"))
    X_test, y_test = split_features_target(pd.read_csv(args.data_dir / "test.csv"))

    metrics = compute_metrics(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    metrics["baseline_accuracy"] = float(accuracy_score(y_test, baseline.predict(X_test)))

    gate = quality_gate(metrics, metrics["baseline_accuracy"], args.min_roc_auc, args.min_f1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.output_dir / "gate.json").write_text(json.dumps(gate, indent=2))
    plot_path = save_plots(model, X_test, y_test, args.output_dir)

    with mlflow.start_run():
        mlflow.set_tag("step", "evaluate")
        mlflow.set_tag("model", type(model["model"]).__name__)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_metric("quality_gate_passed", int(gate["passed"]))
        mlflow.log_artifact(str(plot_path))
        mlflow.log_dict(gate, "gate.json")

    print("Test metrics:", json.dumps(metrics, indent=2))
    for check, ok in gate["checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {check}")
    print(f"Quality gate: {'PASSED' if gate['passed'] else 'FAILED'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the model and apply the quality gate")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-roc-auc", type=float, default=0.88)
    parser.add_argument("--min-f1", type=float, default=0.75)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
