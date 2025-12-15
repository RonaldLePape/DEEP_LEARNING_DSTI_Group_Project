# Script to analyze and compare augmentation strategies from MLflow runs

import mlflow
import pandas as pd
from typing import Dict


MLFLOW_TRACKING_URI = "http://15.188.12.237:5000"

# Define the runs to compare with their MLflow Run IDs 
MODEL_RUNS = {
    "hp_1_lr4e-05_bs128_wd0.012": "77e6b8ee859d4821a328a6aafa51bd65", 
    "aug_0_No_Augmentation": "47c4a518607b4938a075fab9bbe70ecf",
    "aug_1_Base_Augmentation": "86f1dee8e9d64da0b8f673034afca990",
    "aug_2_Base_Geo_Augmentation": "71630f67c15c4cda9cf3830c2a578ea1",
    "aug_0_O_Aug": "fb4bbb97255949129cd45d802955e3eb" 
}

# Augmentation Parameters list to extract
AUG_PARAMS = [
    "v_flip_p",
    "crop_p",
    "color_jitter_p",
    "gaussian_blur_p",
    "gaussian_noise_p",
    "equalize_p",
    "solarize_p"
]

# Hyperparameters list to extract
HP_PARAMS = [
    "learning_rate",
    "batch_size",
    "weight_decay"
]

def get_run_data(run_id: str, augmentation_name: str) -> Dict:
    """
    Load a run and extracts metrics and kornia parameters.
    """

    run = mlflow.get_run(run_id)
    data = run.data
    
    if augmentation_name.count('_') >= 2: 
        name = augmentation_name.split('_', 2)[2] # clean the name
    else:
        name = augmentation_name

    row = {"Augmentation": name}

    # Extract Metrics
    row["F1-Macro"] = data.metrics.get("eval_f1_macro", 0.0)
    row["Accuracy"] = data.metrics.get("eval_accuracy", 0.0)
    row["Loss"] = data.metrics.get("eval_loss", 0.0)

    # Extract Augmentation and Hyperparameters
    ALL_PARAMS = AUG_PARAMS + HP_PARAMS
    for param in ALL_PARAMS:
        val = data.params.get(param, "N/A")
        try:
            row[param] = float(val) # convert to float 
        except (ValueError, TypeError):
            row[param] = val # Keep as string if conversion fails       
    return row


def main():
    print(f"Connecting to MLflow: {MLFLOW_TRACKING_URI}")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    results = [] # initialize results list
 
    for name, run_id in MODEL_RUNS.items():
        row = get_run_data(run_id, name)
        if row:
            results.append(row)

    if not results:
        print("No data found or error IDs.")
        return

    # DataFrame with pandas
    df = pd.DataFrame(results)

    # Sort by F1-Macro descending
    df = df.sort_values(by="F1-Macro", ascending=False)
    # Reorder columns
    metrics_cols = ["F1-Macro", "Accuracy", "Loss"]
    
    # Check which augmentation and hyper parameters are present
    paramameters = [p for p in AUG_PARAMS + HP_PARAMS if p in df.columns]
    
    table_order = ["Augmentation"] + metrics_cols + paramameters
    df = df[table_order]

    # Rounded display
    df_display = df.copy()
    for col in metrics_cols:
        if col in df_display.columns:
            df_display[col] = df_display[col].apply(lambda x: f"{x:.4f}")

    # Save to CSV
    output_file = "augmentation_comparison.csv"
    df_display.to_csv(output_file, index=False)
    print(f"Table saved to '{output_file}'")

if __name__ == "__main__":
    main()