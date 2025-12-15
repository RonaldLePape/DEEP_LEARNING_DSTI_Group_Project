# Add project root to path
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import pandas as pd
import mlflow
import evaluate
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from torchvision.transforms import Normalize
from transformers import AutoModelForImageClassification
from torch.utils.data import DataLoader

from src.models.kornia_stress_test import KorniaStressTest
from src.datasets.dataset_loader import ValDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMAGENET_NORMALIZE = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
DATA_ROOT = "data/PlantVillage_preprocessed"

# Configuration MLflow
mlflow.set_tracking_uri("http://15.188.12.237:5000")

# Mapping of model names to their MLflow run IDs
MODEL_RUNS = {
    "hp_1_lr4e-05_bs128_wd0.012": "77e6b8ee859d4821a328a6aafa51bd65",
    "aug_0_No_Augmentation": "47c4a518607b4938a075fab9bbe70ecf",       
    "aug_1_Base_Augmentation": "86f1dee8e9d64da0b8f673034afca990",     
    "aug_2_Base_Geo_Augmentation": "71630f67c15c4cda9cf3830c2a578ea1"
}

STRESS_TEST_SCENARIOS = [
    {"name": "clean", "level": "original"},
    {"name": "soft", "level": "soft"},
    {"name": "medium", "level": "medium"},
    {"name": "hard", "level": "hard"}
]

accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def plot_confusion_matrix(y_true, y_pred, class_names, title, filename):
    """Generates and saves a confusion matrix image"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"  -> Matrix saved to {filename}")

def evaluate_model_on_scenario(model, dataset):
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)
    all_preds = []
    all_labels = []
    model.eval()
    
    with torch.no_grad():
        for batch in dataloader:
            inputs = batch['pixel_values'].to(device)
            labels = batch['labels']
            outputs = model(inputs)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=-1).cpu()
            
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    
    acc = accuracy_metric.compute(predictions=all_preds, references=all_labels)
    f1 = f1_metric.compute(predictions=all_preds, references=all_labels, average='macro')
    
    return {
        "accuracy": acc["accuracy"], 
        "f1_macro": f1["f1"],
        "preds": all_preds,
        "labels": all_labels
    }

def main():
    results = []
    
    # Create output directory for plots
    plots_dir = Path("stress_test_plots")
    plots_dir.mkdir(exist_ok=True)
    
    for model_name, run_id in MODEL_RUNS.items():
        print(f"\n{'='*70}")
        print(f"Loading model: {model_name} (run_id: {run_id})")
        print(f"{'='*70}\n")
        
        try:
            local_model_dir = Path(f"./temp_models/{model_name}")
            local_model_dir.mkdir(parents=True, exist_ok=True)
            
            client = mlflow.tracking.MlflowClient()
            local_path = client.download_artifacts(run_id, "model", str(local_model_dir))
            
            model = AutoModelForImageClassification.from_pretrained(local_path).to(device)
            
            # Extract class names from the model config
            class_names = list(model.config.id2label.values())
            print(f"Model loaded. Classes: {len(class_names)}")
            
        except Exception as e:
            print(f"Failed to load {model_name}: {e}")
            continue

        for scenario in STRESS_TEST_SCENARIOS:
            scenario_name = scenario['name']
            scenario_level = scenario['level']
            print(f"Evaluating on {scenario_name} (level: {scenario_level})...")
            
            stress_aug = KorniaStressTest(level=scenario_level, device=device)

            class StressDataset(ValDataset):
                def __init__(self, root_dir, normalize_params, stress_transform):
                    super().__init__(root_dir, normalize_params)
                    self.stress_transform = stress_transform

                def __getitem__(self, idx):
                    item = super().__getitem__(idx)
                    img = item['pixel_values'].unsqueeze(0).to(device)
                    img = self.stress_transform(img).squeeze(0).cpu()
                    item['pixel_values'] = img
                    return item

            stress_dataset = StressDataset(f'{DATA_ROOT}/test', IMAGENET_NORMALIZE, stress_aug)
            
            # Get metrics & predictions
            eval_result = evaluate_model_on_scenario(model, stress_dataset)
            
            results.append({
                "model": model_name,
                "run_id": run_id,
                "scenario": scenario_name,
                "level": scenario_level,
                "accuracy": eval_result['accuracy'],
                "f1_macro": eval_result['f1_macro']
            })
            
            # Confusion Matrix plot
            plot_filename = plots_dir / f"cm_{model_name}_{scenario_name}.png"
            plot_confusion_matrix(
                eval_result['labels'], 
                eval_result['preds'], 
                class_names, 
                f"Confusion Matrix: {model_name} ({scenario_name})",
                plot_filename
            )

            print(f" Accuracy: {eval_result['accuracy']:.4f}, F1-Macro: {eval_result['f1_macro']:.4f}\n")

    df = pd.DataFrame(results)
    output_path = Path("Final stress_test_results.csv")
    df.to_csv(output_path, index=False)
    
    print(f"\n{'~'*70}")
    print(f"Results saved to {output_path}")
    print(f"Confusion matrices saved to {plots_dir}/")
    print("~"*70)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()