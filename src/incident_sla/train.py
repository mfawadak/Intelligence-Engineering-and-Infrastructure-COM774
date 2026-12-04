"""
Train the SLA breach classifier with stratified cross-validation and save it.

    python -m incident_sla.train --data-dir data/processed --model-dir models --model-type hist_gradient_boosting
"""

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from incident_sla.features import IncidentFeatureBuilder, split_features_target

MODEL_TYPES = ("logistic_regression", "random_forest", "hist_gradient_boosting")


def build_model(model_type: str, seed: int = 42, learning_rate: float = 0.05,
                max_iter: int = 400, n_estimators: int = 300, c: float = 1.0) -> Pipeline:
    if model_type == "logistic_regression":
        clf = LogisticRegression(C=c, max_iter=2000)
    elif model_type == "random_forest":
        clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    elif model_type == "hist_gradient_boosting":
        clf = HistGradientBoostingClassifier(learning_rate=learning_rate, max_iter=max_iter,
                                             early_stopping=True, random_state=seed)
    else:
        raise ValueError(f"Unknown model_type '{model_type}', choose from {MODEL_TYPES}")
    return Pipeline([("features", IncidentFeatureBuilder()), ("model", clf)])


def train(args) -> None:
    train_df = pd.read_csv(args.data_dir / "train.csv")
    X, y = split_features_target(train_df)

    params = {
        "model_type": args.model_type, "seed": args.seed, "cv_folds": args.cv_folds,
        "learning_rate": args.learning_rate, "max_iter": args.max_iter,
        "n_estimators": args.n_estimators, "C": args.c,
    }
    model = build_model(args.model_type, args.seed, args.learning_rate, args.max_iter, args.n_estimators, args.c)

    with mlflow.start_run():
        mlflow.set_tag("step", "train")
        mlflow.log_params(params)

        cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
        scores = cross_validate(model, X, y, cv=cv, scoring=["roc_auc", "f1", "accuracy"])
        cv_metrics = {
            f"cv_{m}_{stat}": float(getattr(scores[f"test_{m}"], stat)())
            for m in ("roc_auc", "f1", "accuracy") for stat in ("mean", "std")
        }
        mlflow.log_metrics(cv_metrics)
        print(f"{args.model_type}: CV ROC AUC {cv_metrics['cv_roc_auc_mean']:.4f} "
              f"+/- {cv_metrics['cv_roc_auc_std']:.4f}, CV F1 {cv_metrics['cv_f1_mean']:.4f}")

        model.fit(X, y)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_dir / "model.joblib")
    info = {**params, **cv_metrics, "n_features": len(model["features"].feature_names_),
            "features": model["features"].feature_names_}
    (args.model_dir / "train_info.json").write_text(json.dumps(info, indent=2))
    print(f"Model saved to {args.model_dir / 'model.joblib'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SLA breach classifier")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-type", choices=MODEL_TYPES, default="hist_gradient_boosting")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-iter", type=int, default=400)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--c", type=float, default=1.0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
