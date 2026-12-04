"""
Model selection experiment for SLA breach classification and resolution-time
regression. Results are logged to MLflow and saved to artifacts/.

    python scripts/experiment.py
    python scripts/experiment.py --task classification
"""

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score,
    roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from incident_sla.features import IncidentFeatureBuilder, split_features_target
from incident_sla.ingest import RAW_FILE_NAME, ingest
from incident_sla.preprocess import clean_incidents

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = ARTIFACTS_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

MLFLOW_EXPERIMENT = "model-selection"


def download_data() -> Path:
    """Use the DVC-managed raw data, downloading it only if it is missing."""
    raw_csv = RAW_DATA_DIR / RAW_FILE_NAME
    if raw_csv.exists():
        print(f"Raw data already present: {raw_csv}")
        return raw_csv
    return ingest(RAW_DATA_DIR)


def prepare_splits(raw_csv: Path, test_size: float, seed: int):
    """Clean the data and return stratified train/test splits (y holds both targets)."""
    print("\n=== Data preparation ===")
    clean = clean_incidents(pd.read_csv(raw_csv))
    X, _ = split_features_target(clean)
    y = clean[["resolution_hours", "sla_breach"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y["sla_breach"]
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"SLA breach rate - train: {y_train['sla_breach'].mean():.3f}, test: {y_test['sla_breach'].mean():.3f}")
    return X_train, X_test, y_train, y_test


def classification_candidates(seed: int) -> dict:
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, early_stopping=True, random_state=seed),
    }


def regression_candidates(seed: int) -> dict:
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=400, early_stopping=True, random_state=seed),
    }


def make_pipeline(estimator) -> Pipeline:
    """Feature engineering + model in one object, so one file can be deployed."""
    return Pipeline([("features", IncidentFeatureBuilder()), ("model", estimator)])


def simple_params(estimator) -> dict:
    """Keep MLflow params short and readable."""
    return {k: v for k, v in estimator.get_params().items()
            if isinstance(v, (int, float, str, bool)) or v is None}


def setup_mlflow() -> None:
    if os.environ.get("MLFLOW_TRACKING_URI"):
        print(f"MLflow tracking URI from environment: {mlflow.get_tracking_uri()}")
    else:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri("sqlite:///" + (ARTIFACTS_DIR / "mlflow.db").as_posix())
        print(f"MLflow tracking URI (local): {mlflow.get_tracking_uri()}")

    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(
            MLFLOW_EXPERIMENT, artifact_location=(ARTIFACTS_DIR / "mlruns").as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def classification_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_precision": precision_score(y_true, y_pred, zero_division=0),
        "test_recall": recall_score(y_true, y_pred, zero_division=0),
        "test_f1": f1_score(y_true, y_pred, zero_division=0),
        "test_roc_auc": roc_auc_score(y_true, y_proba),
    }


def run_classification(X_train, X_test, y_train, y_test, seed: int, cv_folds: int) -> pd.DataFrame:
    print("\n=== Classification: SLA breach ===")
    y_tr, y_te = y_train["sla_breach"], y_test["sla_breach"]
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    rows, fitted = [], {}

    for name, estimator in classification_candidates(seed).items():
        with mlflow.start_run(run_name=f"clf_{name}"):
            start = time.perf_counter()
            pipe = make_pipeline(estimator)
            cv_res = cross_validate(pipe, X_train, y_tr, cv=cv, scoring=["roc_auc", "f1"], n_jobs=1)
            pipe.fit(X_train, y_tr)
            proba = pipe.predict_proba(X_test)[:, 1]
            metrics = classification_metrics(y_te, pipe.predict(X_test), proba)
            metrics.update({
                "cv_roc_auc_mean": cv_res["test_roc_auc"].mean(),
                "cv_roc_auc_std": cv_res["test_roc_auc"].std(),
                "cv_f1_mean": cv_res["test_f1"].mean(),
                "train_seconds": time.perf_counter() - start,
            })
            mlflow.set_tags({"task": "classification", "target": "sla_breach", "model": name})
            mlflow.log_params({"model": name, "n_features": len(pipe["features"].feature_names_),
                               "cv_folds": cv_folds, **simple_params(estimator)})
            mlflow.log_metrics(metrics)

        fitted[name] = pipe
        rows.append({"model": name, **metrics})
        print(f"{name:<24} cv_auc={metrics['cv_roc_auc_mean']:.4f}±{metrics['cv_roc_auc_std']:.4f} "
              f"test_auc={metrics['test_roc_auc']:.4f} f1={metrics['test_f1']:.4f} "
              f"acc={metrics['test_accuracy']:.4f}")

    results = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False)
    best = results.iloc[0]["model"]
    save_best(fitted[best], "sla_breach_classifier", results, "classification")
    plot_classifier(fitted[best], best, X_test, y_te)
    plot_feature_importance(fitted[best], best, X_test, y_te, "sla_breach", scoring="roc_auc", seed=seed)
    return results


def plot_classifier(pipe, name, X_test, y_test) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_estimator(
        pipe, X_test, y_test, display_labels=["Met SLA", "Breached"], cmap="Blues", ax=axes[0])
    axes[0].set_title(f"Confusion matrix ({name})")
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=axes[1], name=name)
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1].set_title("ROC curve (test set)")
    fig.tight_layout()
    save_figure(fig, "sla_breach_confusion_roc.png")


def run_regression(X_train, X_test, y_train, y_test, seed: int, cv_folds: int) -> pd.DataFrame:
    print("\n=== Regression: log resolution hours ===")
    cap = y_train["resolution_hours"].quantile(0.99)
    y_tr = np.log1p(y_train["resolution_hours"].clip(upper=cap))
    y_te = np.log1p(y_test["resolution_hours"].clip(upper=cap))
    print(f"Resolution hours capped at train 99th percentile: {cap:.1f} h")

    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    rows, fitted = [], {}

    for name, estimator in regression_candidates(seed).items():
        with mlflow.start_run(run_name=f"reg_{name}"):
            start = time.perf_counter()
            pipe = make_pipeline(estimator)
            cv_res = cross_validate(pipe, X_train, y_tr, cv=cv,
                                    scoring=["neg_root_mean_squared_error", "r2"], n_jobs=1)
            pipe.fit(X_train, y_tr)
            pred = pipe.predict(X_test)
            hours_true, hours_pred = np.expm1(y_te), np.expm1(pred)
            metrics = {
                "test_rmse_log": root_mean_squared_error(y_te, pred),
                "test_mae_log": mean_absolute_error(y_te, pred),
                "test_r2_log": r2_score(y_te, pred),
                "test_mae_hours": mean_absolute_error(hours_true, hours_pred),
                "test_median_ae_hours": float(np.median(np.abs(hours_true - hours_pred))),
                "cv_rmse_log_mean": -cv_res["test_neg_root_mean_squared_error"].mean(),
                "cv_rmse_log_std": cv_res["test_neg_root_mean_squared_error"].std(),
                "cv_r2_mean": cv_res["test_r2"].mean(),
                "train_seconds": time.perf_counter() - start,
            }
            mlflow.set_tags({"task": "regression", "target": "log_resolution_hours", "model": name})
            mlflow.log_params({"model": name, "n_features": len(pipe["features"].feature_names_),
                               "cv_folds": cv_folds, "target_cap_hours": round(cap, 2),
                               **simple_params(estimator)})
            mlflow.log_metrics(metrics)

        fitted[name] = pipe
        rows.append({"model": name, **metrics})
        print(f"{name:<24} cv_rmse={metrics['cv_rmse_log_mean']:.4f}±{metrics['cv_rmse_log_std']:.4f} "
              f"test_rmse={metrics['test_rmse_log']:.4f} r2={metrics['test_r2_log']:.4f} "
              f"median_ae={metrics['test_median_ae_hours']:.1f}h")

    results = pd.DataFrame(rows).sort_values("cv_rmse_log_mean")
    best = results.iloc[0]["model"]
    save_best(fitted[best], "resolution_time_regressor", results, "regression")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_te, fitted[best].predict(X_test), s=4, alpha=0.3)
    lims = [y_te.min(), y_te.max()]
    ax.plot(lims, lims, "k--", linewidth=1)
    ax.set_xlabel("Actual log(1 + hours)")
    ax.set_ylabel("Predicted log(1 + hours)")
    ax.set_title(f"Predicted vs actual ({best})")
    fig.tight_layout()
    save_figure(fig, "resolution_pred_vs_actual.png")
    plot_feature_importance(fitted[best], best, X_test, y_te, "resolution_time",
                            scoring="neg_root_mean_squared_error", seed=seed)
    return results


def save_figure(fig, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_feature_importance(pipe, name, X_test, y_test, prefix, scoring, seed, top_n=15) -> None:
    """Permutation importance on the test set (works for every model type)."""
    from sklearn.inspection import permutation_importance

    features = pipe["features"]
    X_feat = features.transform(X_test)
    result = permutation_importance(pipe["model"], X_feat, y_test, scoring=scoring,
                                    n_repeats=5, random_state=seed, n_jobs=-1)
    imp = pd.Series(result.importances_mean, index=features.feature_names_).sort_values()
    imp.to_csv(RESULTS_DIR / f"{prefix}_feature_importance.csv", header=["importance"])

    fig, ax = plt.subplots(figsize=(7, 5.5))
    imp.tail(top_n).plot.barh(ax=ax, color="steelblue")
    ax.set_title(f"Top {top_n} features by permutation importance ({name})")
    ax.set_xlabel(f"Mean drop in {scoring}")
    fig.tight_layout()
    save_figure(fig, f"{prefix}_feature_importance.png")


def save_best(pipe, model_name: str, results: pd.DataFrame, task: str) -> None:
    """Save the comparison table and the best pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(RESULTS_DIR / f"{task}_model_comparison.csv", index=False)
    joblib.dump(pipe, MODELS_DIR / f"{model_name}.joblib")

    best_row = results.iloc[0].to_dict()
    with open(RESULTS_DIR / f"{task}_best_metrics.json", "w") as f:
        json.dump(best_row, f, indent=2, default=float)

    print(f"Best {task} model: {best_row['model']} -> {MODELS_DIR / (model_name + '.joblib')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COM774 CW2 local experiments")
    parser.add_argument("--data", type=Path, default=None,
                        help="Path to incident_event_log.csv (downloads from Kaggle if omitted)")
    parser.add_argument("--task", choices=["classification", "regression", "both"], default="both")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_csv = args.data or download_data()

    X_train, X_test, y_train, y_test = prepare_splits(raw_csv, args.test_size, args.seed)
    setup_mlflow()

    summary = {}
    if args.task in ("classification", "both"):
        summary["classification"] = run_classification(
            X_train, X_test, y_train, y_test, args.seed, args.cv_folds)
    if args.task in ("regression", "both"):
        summary["regression"] = run_regression(
            X_train, X_test, y_train, y_test, args.seed, args.cv_folds)

    print("\n=== Summary ===")
    with pd.option_context("display.width", 200, "display.precision", 4):
        for task, table in summary.items():
            print(f"\n{task}:")
            print(table.drop(columns=["train_seconds"]).to_string(index=False))
    print(f"\nOutputs written to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
