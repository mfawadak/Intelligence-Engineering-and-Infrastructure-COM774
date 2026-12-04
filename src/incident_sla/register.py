"""
Register the model in the Azure ML model registry if the quality gate passed.

    python -m incident_sla.register --model-dir <model> --report-dir <report> --model-name incident-sla-classifier
"""

import argparse
import json
from pathlib import Path

import joblib
import mlflow

import incident_sla


def register(model_dir: Path, report_dir: Path, model_name: str) -> None:
    gate = json.loads((report_dir / "gate.json").read_text())
    metrics = json.loads((report_dir / "metrics.json").read_text())

    with mlflow.start_run():
        mlflow.set_tag("step", "register")
        mlflow.log_metric("quality_gate_passed", int(gate["passed"]))

        if not gate["passed"]:
            failed = [name for name, ok in gate["checks"].items() if not ok]
            print(f"Quality gate FAILED ({failed}). Model NOT registered.")
            mlflow.set_tag("registered", "false")
            return

        model = joblib.load(model_dir / "model.joblib")
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=model_name,
            code_paths=[str(Path(incident_sla.__file__).parent)],
        )
        mlflow.set_tag("registered", "true")
        print(f"Quality gate PASSED (test ROC AUC {metrics['roc_auc']:.4f}). Registered '{model_name}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Register the model if the quality gate passed")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="incident-sla-classifier")
    args = parser.parse_args()
    register(args.model_dir, args.report_dir, args.model_name)


if __name__ == "__main__":
    main()
