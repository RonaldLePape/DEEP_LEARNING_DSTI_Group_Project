# This script fetches the best model artifacts from an MLflow experiment using the provided RUN_ID.
import mlflow
import shutil
import os

# Give the best model RUN_ID from your MLflow experiment: 
RUN_ID = "77e6b8ee859d4821a328a6aafa51bd65" 
mlflow.set_tracking_uri("http://15.188.12.237:5000")

# Download from S3
temp_path = mlflow.artifacts.download_artifacts(run_id=RUN_ID, artifact_path="model")

# Create the model folder
target_dir = "model"
if os.path.exists(target_dir):
    shutil.rmtree(target_dir)
shutil.copytree(temp_path, target_dir)
print(f"Best model artifacts downloaded to: {target_dir}")