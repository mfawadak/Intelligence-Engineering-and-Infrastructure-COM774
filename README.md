# Incident SLA Breach Prediction

COM774 CW2 MLOps project. A classifier predicts whether an IT service incident will **breach its
Service Level Agreement (SLA)**. It is trained on the [Incident Event Log](https://www.kaggle.com/datasets/vipulshinde/incident-response-log)
dataset and runs as a reproducible DVC pipeline locally and as an Azure Machine Learning pipeline in the cloud.

## Pipeline

```mermaid
flowchart LR
    A[Raw data<br/>Kaggle / Azure data asset] --> B[Preprocess]
    B --> C[Train<br/>5-fold CV]
    C --> D[Evaluate<br/>quality gate]
    D -->|passed| E[Register model]
    E --> F[Online endpoint]
    D -->|failed| G[Not registered]
```

A model is only registered if it meets these on the held-out test set:

| Check | Threshold |
|---|---|
| ROC AUC | ≥ 0.88 |
| F1 | ≥ 0.75 |
| Accuracy | > majority-class baseline (0.587) |

## Results

Two iterations, run as Azure ML pipelines:

| Iteration | Model | ROC AUC | F1 | Gate |
|---|---|---|---|---|
| 1 | Logistic regression | 0.852 | 0.706 | Failed, not registered |
| 2 | Histogram gradient boosting | 0.924 | 0.807 | Passed, registered and deployed |

## Tech stack

| Area | Tool |
|---|---|
| Pipeline and data versioning | DVC |
| Experiment tracking | MLflow (local `mlruns/`, Azure ML Studio in the cloud) |
| Cloud (PaaS) | Azure ML: data asset, compute cluster, pipeline, model registry, managed online endpoint |
| Testing and CI | pytest, GitHub Actions |
| Model | scikit-learn |

## Getting started

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

**Run locally**

```powershell
dvc repro
dvc metrics show
```

Change `model_type` in `params.yaml`, then run `dvc repro` and `dvc metrics diff` to compare iterations.

**Run on Azure ML**

Create a workspace, a compute cluster named `cpu-cluster` and a data asset named `incident-event-log` in
Azure ML Studio, then download the workspace `config.json` into `azure/`.

```powershell
python azure/run_pipeline.py --wait
python azure/deploy.py
python azure/deploy.py --delete
```

The Azure CLI is not needed; the scripts sign in through the browser.

## Project structure

```
├── params.yaml          all settings: data split, model, quality gate, Azure names
├── dvc.yaml             local pipeline
├── src/incident_sla/    ingest, preprocess, features, train, evaluate, register
├── src/score.py         endpoint scoring script
├── azure/               pipeline components, environment, submit and deploy scripts
├── tests/               unit tests on synthetic data
├── scripts/             model selection experiment
└── notebook/            CW1 analysis
```
