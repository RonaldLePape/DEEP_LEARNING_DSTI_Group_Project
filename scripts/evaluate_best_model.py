# Add project root to path
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import mlflow
from torchvision.transforms import Normalize
from transformers import AutoModelForImageClassification, Trainer
from evaluate import load
from mlflow.tracking import MlflowClient

# ValDataset class and DATA_ROOT constant are retreived from fine tuning script
# ValDataset class is re-used to load Test set because it does so without doing any augmentation   
from src.datasets.dataset_loader import ValDataset # reuse your dataset & paths

# --- MLFLOW CONFIGURATION ---

# MLflow tracking server URL
MLFLOW_TRACKING_URI = "http://15.188.12.237:5000"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Mapping of the best model and its MLflow Run ID (update if needed)
BEST_MODEL_RUN = {
    "name": "hp_1_lr4e-05_bs128_wd0.012",
    "run_id": "77e6b8ee859d4821a328a6aafa51bd65" 
}

# Temporary local directory for downloading the model artifacts
TEMP_MODEL_DIR = Path("./temp_best_model_mlflow")

# --- CONFIGURATION ---

# CPU or GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Normalization same as during training (ImageNet stats)
IMAGENET_NORMALIZE = Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

# --- Metrics computation ---

accuracy_metric = load("accuracy")
f1_metric = load("f1")

def compute_metrics(eval_pred):
    '''
    Compute the average macro F1 score in the case of multi-class model.
    It ensure that the F1 score is averaged over all classes equally as the PlantVillage
    dataset is unbalanced. 
    '''
    logits, labels = eval_pred
    # Convert logits to predictions
    preds = torch.from_numpy(logits).argmax(dim=-1).numpy()
    
    # Compute accuracy and macro F1 score
    acc = accuracy_metric.compute(predictions=preds, references=labels)
    f1 = f1_metric.compute(predictions=preds, references=labels, average="macro")

    assert acc is not None and f1 is not None
    return {
            "accuracy": acc["accuracy"],
            "f1_macro": f1["f1"]
        }

# --- LOAD BEST MODEL AND TEST DATASET ---

# 1. DOWNLOADING MODEL FROM MLFLOW
print(f"Connecting to MLflow at {MLFLOW_TRACKING_URI}...")
run_id = BEST_MODEL_RUN["run_id"]
model_name = BEST_MODEL_RUN["name"]

try:
    # Clean up the temporary directory before downloading
    if TEMP_MODEL_DIR.exists():
        import shutil
        shutil.rmtree(TEMP_MODEL_DIR)
        
    client = MlflowClient()
    
    # Download the "model" artifact from the specified run_id
    local_model_path = client.download_artifacts(run_id, "model", str(TEMP_MODEL_DIR))
    
    print(f"Model artifacts downloaded to: {local_model_path}")

    # 2. LOADING THE MODEL
    print(f"Loading best model '{model_name}' from downloaded path...")
    # The 'local_model_path' is the directory containing config.json and model.safetensors
    model = AutoModelForImageClassification.from_pretrained(local_model_path).to(DEVICE)
    print("Model loaded successfully.")

except Exception as e:
    print(f"Error loading model from MLflow run {run_id}: {e}")
    # Exit the script if the model cannot be loaded
    sys.exit(1)


# 3. LOADING THE TEST DATASET
test_dataset = ValDataset(
    root_dir="data/PlantVillage_preprocessed/test",
    normalize_params=IMAGENET_NORMALIZE
)

print(f"Test samples: {len(test_dataset)}")

# --- EVALUATE THE MODEL ON THE TEST SET ---

# Import necessary classes for Trainer arguments
from transformers import TrainingArguments

# Define dummy arguments to disable MLflow logging during evaluation
dummy_args = TrainingArguments(
    output_dir='.',
    report_to=[],  
    logging_steps=10000000, # prevent accidental logging
)

trainer = Trainer(
    model=model,
    args=dummy_args, 
    compute_metrics=compute_metrics
)

metrics = trainer.evaluate(test_dataset)
print("\n=== TEST RESULTS ===")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")