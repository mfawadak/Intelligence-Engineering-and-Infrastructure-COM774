"""
Scoring script for the Azure ML managed online endpoint.

Request:  {"data": [ {<cleaned incident fields>}, ... ]}
Response: {"sla_breach_probability": [...], "sla_breach_prediction": [...]}
"""

import json
import os
from pathlib import Path

import mlflow.sklearn
import pandas as pd

model = None


def init():
    global model
    model_root = Path(os.environ["AZUREML_MODEL_DIR"])
    mlmodel = next(model_root.rglob("MLmodel"))
    model = mlflow.sklearn.load_model(str(mlmodel.parent))
    print(f"Model loaded from {mlmodel.parent}")


def run(raw_data):
    try:
        records = json.loads(raw_data)["data"]
        X = pd.DataFrame(records)
        proba = model.predict_proba(X)[:, 1]
        return {
            "sla_breach_probability": [round(float(p), 4) for p in proba],
            "sla_breach_prediction": [int(p >= 0.5) for p in proba],
        }
    except Exception as exc:
        return {"error": str(exc)}
