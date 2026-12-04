"""
Submit the training pipeline to Azure ML:
preprocess -> train -> evaluate -> register.

    python azure/run_pipeline.py
    python azure/run_pipeline.py --wait
"""

import argparse

from azure.ai.ml import Input, dsl, load_component

from workspace import AZURE_DIR, get_ml_client, load_params

COMPONENTS = AZURE_DIR / "components"


def build_pipeline(params: dict):
    preprocess = load_component(source=COMPONENTS / "preprocess.yml")
    train = load_component(source=COMPONENTS / "train.yml")
    evaluate = load_component(source=COMPONENTS / "evaluate.yml")
    register = load_component(source=COMPONENTS / "register.yml")

    data_p, train_p, eval_p, az = params["data"], params["train"], params["evaluate"], params["azure"]

    @dsl.pipeline(
        compute=az["compute"],
        description="Incident SLA breach: preprocess, train, evaluate with quality gate, register",
    )
    def incident_sla_pipeline(raw_data):
        prep_step = preprocess(raw_data=raw_data, test_size=data_p["test_size"], seed=data_p["seed"])

        train_step = train(
            processed_data=prep_step.outputs.processed_data,
            model_type=train_p["model_type"],
            cv_folds=train_p["cv_folds"],
            seed=data_p["seed"],
            learning_rate=train_p["learning_rate"],
            max_iter=train_p["max_iter"],
            n_estimators=train_p["n_estimators"],
            c=train_p["c"],
        )

        eval_step = evaluate(
            processed_data=prep_step.outputs.processed_data,
            model=train_step.outputs.model,
            min_roc_auc=eval_p["min_roc_auc"],
            min_f1=eval_p["min_f1"],
        )

        register_step = register(  # noqa: F841
            model=train_step.outputs.model,
            report=eval_step.outputs.report,
            model_name=az["model_name"],
        )

    raw = Input(type="uri_file", path=f"azureml:{az['data_asset']}:{az['data_version']}")
    return incident_sla_pipeline(raw_data=raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit the Azure ML training pipeline")
    parser.add_argument("--wait", action="store_true", help="stream logs until the pipeline finishes")
    args = parser.parse_args()

    params = load_params()
    ml_client = get_ml_client()

    job = build_pipeline(params)
    model_type = params["train"]["model_type"]
    job.display_name = f"sla-pipeline-{model_type}"
    job.tags = {"model_type": model_type, "data_version": params["azure"]["data_version"]}

    job = ml_client.jobs.create_or_update(job, experiment_name=params["azure"]["experiment"])
    print(f"Submitted pipeline '{job.name}' ({model_type})")
    print(f"Open in Azure ML Studio: {job.studio_url}")

    if args.wait:
        ml_client.jobs.stream(job.name)


if __name__ == "__main__":
    main()
