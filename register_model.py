from mlflow.tracking import MlflowClient
import mlflow
# Initialize the MLflow Client
client = MlflowClient()

# Replace with the run_id of the run where the model was logged
run_id = "acefc14101584f3c81c45cce8d103cf2"

# Replace with the artifact path inside the run
model_path = "random_forest"

# Confirm the artifact path exists in the run
root_artifacts = [f.path for f in client.list_artifacts(run_id, "")]
print("Root artifacts in run:", root_artifacts)
model_artifacts = [f.path for f in client.list_artifacts(run_id, model_path)]
print(f"Artifacts under '{model_path}' in run:", model_artifacts)
if not model_artifacts:
    raise ValueError(f"Model path '{model_path}' not found in run '{run_id}' artifacts")

# Construct the model URI
model_uri = f"runs:/{run_id}/{model_path}"
print("Registering model from", model_uri)

# Register the model in the model registry
model_name = "randomforestmodel"
result = mlflow.register_model(model_uri, model_name)

import time
time.sleep(5)

# Add a description to the registered model version
client.update_model_version(
    name=model_name,
    version=result.version,
    description="This is a RandomForest model trained to predict diabetes outcomes based on Pima Indians Diabetes Dataset."
)

client.set_model_version_tag(
    name=model_name,
    version=result.version,
    key="experiment",
    value="diabetes prediction"
)

client.set_model_version_tag(
    name=model_name,
    version=result.version,
    key="day",
    value="sat"
)
print(f"Model registered with name: {model_name} and version: {result.version}")
print(f"Added tags to model {model_name} version {result.version}")

# Get and print the registered model information
registered_model = client.get_registered_model(model_name)
print("Registered Model Information:")
print(f"Name: {registered_model.name}")
print(f"Creation Timestamp: {registered_model.creation_timestamp}")
print(f"Last Updated Timestamp: {registered_model.last_updated_timestamp}")
print(f"Description: {registered_model.description}")