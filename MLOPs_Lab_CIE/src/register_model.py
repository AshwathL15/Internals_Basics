import mlflow

model_name = "mediqueue-wait-time-min-predictor"

client = mlflow.tracking.MlflowClient()

# Get latest run
experiment = mlflow.get_experiment_by_name("mediqueue-wait-time-min")
runs = client.search_runs(experiment.experiment_id, order_by=["metrics.mae ASC"])

best_run = runs[0]

model_uri = f"runs:/{best_run.info.run_id}/GradientBoosting"

result = mlflow.register_model(model_uri, model_name)

output = {
    "registered_model_name": model_name,
    "version": result.version,
    "run_id": best_run.info.run_id,
    "source_metric": "mae",
    "source_metric_value": best_run.data.metrics["mae"]
}

import json
with open("results/step3_s6.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 3 Done ✅")