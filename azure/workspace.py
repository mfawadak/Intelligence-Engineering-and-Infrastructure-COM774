"""
Connect to the Azure ML workspace using azure/config.json.
Set AZURE_AUTH=device for device-code sign-in and AZURE_TENANT_ID to pick a tenant.
"""

import os
from pathlib import Path

import yaml
from azure.ai.ml import MLClient
from azure.identity import DeviceCodeCredential, InteractiveBrowserCredential

AZURE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AZURE_DIR.parent
CONFIG_PATH = AZURE_DIR / "config.json"


def load_params() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text())


def get_ml_client() -> MLClient:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"{CONFIG_PATH} not found. Download config.json from your Azure ML workspace page "
            "in the Azure portal and save it in the azure/ folder."
        )
    tenant = os.environ.get("AZURE_TENANT_ID")
    if os.environ.get("AZURE_AUTH", "").lower() == "device":
        credential = DeviceCodeCredential(tenant_id=tenant)
    else:
        credential = InteractiveBrowserCredential(tenant_id=tenant)
    return MLClient.from_config(credential=credential, path=str(CONFIG_PATH))
