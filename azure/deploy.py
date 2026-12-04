"""
Deploy the latest registered model to a managed online endpoint and test it.

    python azure/deploy.py
    python azure/deploy.py --test-only
    python azure/deploy.py --delete
"""

import argparse
import json

import pandas as pd
from azure.ai.ml.entities import (
    CodeConfiguration, Environment, ManagedOnlineDeployment, ManagedOnlineEndpoint,
)

from workspace import AZURE_DIR, PROJECT_ROOT, get_ml_client, load_params

DEPLOYMENT = "blue"
SAMPLE_REQUEST = AZURE_DIR / "sample_request.json"
NON_FEATURE_COLS = ["number", "made_sla", "resolved_at", "resolution_hours", "sla_breach"]


def write_sample_request(n: int = 5) -> pd.Series:
    """Take a few test incidents (from `dvc repro`) and save them as a request body."""
    test = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv").sample(n, random_state=7)
    features = test.drop(columns=[c for c in NON_FEATURE_COLS if c in test.columns])
    SAMPLE_REQUEST.write_text(json.dumps({"data": json.loads(features.to_json(orient="records"))}, indent=2))
    return test["sla_breach"]


def deploy(ml_client, az: dict) -> None:
    model = ml_client.models.get(name=az["model_name"], label="latest")
    print(f"Deploying model {model.name} version {model.version}")

    endpoint = ManagedOnlineEndpoint(
        name=az["endpoint_name"], auth_mode="key",
        description="Predicts whether an IT incident will breach its SLA",
    )
    print("Creating endpoint (a few minutes)...")
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()

    deployment = ManagedOnlineDeployment(
        name=DEPLOYMENT,
        endpoint_name=az["endpoint_name"],
        model=model,
        environment=Environment(
            image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
            conda_file=str(AZURE_DIR / "environment.yml"),
        ),
        code_configuration=CodeConfiguration(code=str(PROJECT_ROOT / "src"), scoring_script="score.py"),
        instance_type=az["instance_type"],
        instance_count=1,
    )
    print("Creating deployment (10-20 minutes the first time)...")
    ml_client.online_deployments.begin_create_or_update(deployment).result()

    endpoint.traffic = {DEPLOYMENT: 100}
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()
    print(f"Scoring URI: {ml_client.online_endpoints.get(az['endpoint_name']).scoring_uri}")


def test_endpoint(ml_client, az: dict) -> None:
    actual = write_sample_request()
    response = ml_client.online_endpoints.invoke(
        endpoint_name=az["endpoint_name"], deployment_name=DEPLOYMENT, request_file=str(SAMPLE_REQUEST))
    result = json.loads(response)
    if isinstance(result, str):
        result = json.loads(result)
    print(f"Request saved in {SAMPLE_REQUEST}")
    print("Endpoint response:", json.dumps(result, indent=2))
    if "sla_breach_prediction" in result:
        print("Actual sla_breach:   ", actual.tolist())
        print("Predicted sla_breach:", result["sla_breach_prediction"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy, test or delete the online endpoint")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()

    az = load_params()["azure"]
    ml_client = get_ml_client()

    if args.delete:
        print(f"Deleting endpoint {az['endpoint_name']}...")
        ml_client.online_endpoints.begin_delete(name=az["endpoint_name"]).result()
        print("Deleted.")
        return
    if not args.test_only:
        deploy(ml_client, az)
    test_endpoint(ml_client, az)


if __name__ == "__main__":
    main()
