# --- Standard Library Imports ---
import sys
import time
import warnings
import traceback
import tempfile
from pathlib import Path

# --- Path Configuration ---
# Used to manage the import from the folder structure
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# --- PyTorch Libraries ---
import torch
from torchvision.transforms import Normalize

# Hugging Face Transformers
# Trainer: Manages the training loop automatically
# TrainingArguments: configures the training hyperparameters
# AutoModel: creates the selected Model from Hugging Face
from transformers import Trainer, TrainingArguments, AutoModelForImageClassification, EarlyStoppingCallback

# Tracking & Logging
import mlflow
import wandb  

# --- Local Project ---
from src.config.augmentation_grid import AUGMENTATION_GRID
from src.config.hyperparameter_grid import DEFAULT_HYPERPARAMETER
from src.models.kornia_augmentation import KorniaAugmentation
from src.datasets.dataset_loader import AugmentedDataset, ValDataset
from src.utils.training_utils import (
    set_seed, 
    compute_metrics, 
    cleanup_gpu_memory, 
    cleanup_training_objects
)

# --------------------------------------------------------

def main():
    """
    Main training function - Grid search over augmentations with DEFAULT hyperparameters
    """
    # The selected model (MobileNetV2) was pre-trained on ImageNet. 
    # Its weights expect input data to be normalized based on ImageNet. 
    SEED = 42
    IMAGENET_NORMALIZE = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    DATA_ROOT = "data/PlantVillage_preprocessed"
    MODEL_NAME = "google/mobilenet_v2_1.4_224"

    set_seed(SEED) # Set seed value for reproducibility

    
    warnings.filterwarnings("ignore", category=FutureWarning)
    
    # --- MLflow setup --- 
    # Elastic address of the EC2 server on AWS (Remote tracking)
    MLFLOW_TRACKING_URI = "http://15.188.12.237:5000" # Elastic IP
    MLFLOW_EXPERIMENT_NAME = "AugmentationSearch_FinalVersion" 
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME) # Group runs 
    
    # Wrapped in tempfile to avoid local folders ---
    with tempfile.TemporaryDirectory() as temp_dir:
        RESULTS_BASE_DIR = Path(temp_dir)
        
        # --- torch_device setup ---
        # compute on the GPU if available, if not use the CPU 
        # HF Trainer could handle the device type, but as we want to use Kornia on the GPU, we need to specify it.
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\nDevice: {device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")
        # --- variable initialisation ---
        results_summary = [] # create an empty dictionary to stock return results
        best_augmentation = None
        best_overall_val_acc = 0
        
        print(f"Loading model: {MODEL_NAME}")
        # --- Loop over the augmentation grid ---
        # AUGMENTATION_GRID is a list where the loop will extract the id and the name and probabilities from the configuration
        # {
        #      'name': 'O_Aug', # Original - no augmentation =====> aug_config['name'] 
        #       'v_flip_p': 0.0,                             =====> aug_config.get('v_flip_p', 0.0),
        #       'crop_p': 0.0,      
        #       'color_jitter_p': 0.0,
        #       'gaussian_blur_p': 0.0,
        #      'crop_resize_p': 0.0,
        #      'gaussian_noise_p': 0.0,
        #      'equalize_p': 0.0,
        #      'solarize_p': 0.0,
        #  },    
        for aug_idx, aug_config in enumerate(AUGMENTATION_GRID): 
            
            aug_name = aug_config['name'] 
            
            try:
                augmentation = KorniaAugmentation(
                    v_flip_p=aug_config.get('v_flip_p', 0.0),
                    crop_p=aug_config.get('crop_p', 0.0),
                    color_jitter_p=aug_config.get('color_jitter_p', 0.0),
                    gaussian_blur_p=aug_config.get('gaussian_blur_p', 0.0),
                    gaussian_noise_p=aug_config.get('gaussian_noise_p', 0.0),
                    equalize_p=aug_config.get('equalize_p', 0.0),
                    solarize_p=aug_config.get('solarize_p', 0.0),
                ).to(device)
                
                # For explanation of the Dataset architecture, see dataset_loader.py
                train_dataset = AugmentedDataset(
                    f'{DATA_ROOT}/train',
                    augmentation,
                    IMAGENET_NORMALIZE,
                    device=device # The augmentation could run on CPU or  GPU if available
                )

                val_dataset = ValDataset(
                    f'{DATA_ROOT}/val',
                    IMAGENET_NORMALIZE
                )
                          
            except Exception as e:
                print(f"Failed to load datasets: {str(e)}\n")
                traceback.print_exc()
                continue
            # Log hyperparameters configuration to MLflow 
            # Using a grid search, we keep the DEFAULT_HYPERPARAMETER for each augmentation set
            hyperparams = DEFAULT_HYPERPARAMETER[0]
            run_id = f"aug_{aug_idx}_{aug_name}"
            model = None
            trainer = None
            
            try:
                with mlflow.start_run(run_name=run_id):# Start a new MLflow run for each augmentation configuration
                    
                    # --- WANDB INIT ---
                    wandb.init(
                        entity="victor-coppin-dsti-biot",
                        project="TEST_DEBUG",
                        name=run_id,
                        config={
                            "augmentation_name": aug_name,
                            **{k: v for k, v in aug_config.items() if k != 'name'},
                            **augmentation.fixed_params,
                            "learning_rate": hyperparams['learning_rate'],
                            "batch_size": hyperparams['batch_size'],
                            "model": MODEL_NAME
                        }
                    )
                    # the trainer will convert the class names to IDs automatically, so we need to provide the mapping
                    # in order to retrieve the class names later.
                    labels = sorted(train_dataset.class_to_idx, key=train_dataset.class_to_idx.get)
                    label2id = {name: i for i, name in enumerate(labels)}
                    id2label = {i: name for name, i in label2id.items()}
                    # --- Logging Parameters to MLflow ---
                    # We log dynamically the augmentation probabilities from the augmentation_grid 
                    # and the hyperparameters from the DEFAULT_HYPERPARAMETER
                    mlflow.log_params({
                        "augmentation_name": aug_name,
                        "num_classes": len(labels),
                        # Log probabilities from the grid
                        **{k: v for k, v in aug_config.items() if k != 'name'},
                        # Log fixed intensities from the kornia_augmentation class
                        **augmentation.fixed_params, 
                        # Log training hyperparameters
                        "learning_rate": hyperparams['learning_rate'],
                        "batch_size": hyperparams['batch_size'],
                        "num_epochs": hyperparams['num_epochs'],
                        "weight_decay": hyperparams['weight_decay'],
                        # Log Context
                        "device": str(device),
                        "model": MODEL_NAME,
                        "seed": SEED,
                    })
                    # Load model
                    try:
                        model = AutoModelForImageClassification.from_pretrained(
                            MODEL_NAME,
                            num_labels=len(labels),
                            id2label=id2label,
                            label2id=label2id,
                            ignore_mismatched_sizes=True
                        ).to(device)
                        print(f"Classes détectées: {len(labels)}")
                        print("Model loaded successfully")
                    except Exception as e:
                        print(f"Failed to load model: {str(e)}")
                        raise

                    output_dir = RESULTS_BASE_DIR / f"{aug_name}"
                    output_dir.mkdir(exist_ok=True, parents=True)
                    # Training arguments
                    training_args = TrainingArguments(
                        output_dir=str(output_dir),
                        eval_strategy='epoch',
                        save_strategy='epoch',
                        learning_rate=hyperparams['learning_rate'],
                        per_device_train_batch_size=hyperparams['batch_size'],
                        per_device_eval_batch_size=hyperparams['batch_size'],
                        num_train_epochs=hyperparams['num_epochs'],
                        weight_decay=hyperparams['weight_decay'],
                        load_best_model_at_end=True,
                        metric_for_best_model='f1_macro',# maximize the metric F1-macro
                        greater_is_better=True,
                        logging_steps=50,
                        save_total_limit=2,# limit the total amount of checkpoints. Deletes the older checkpoints
                        seed=SEED,
                        warmup_ratio=0.1,# help stabilize training
                        lr_scheduler_type='cosine',
                        dataloader_num_workers=0,# Kornia could have issues with multi-process
                        fp16=False,
                        bf16=True if torch.cuda.is_available() else False,
                        remove_unused_columns=False,
                        report_to=["wandb"],  # W&B link 
                        run_name=run_id
                    )
                    # Callbacks for early stopping
                    callbacks = [
                        EarlyStoppingCallback(
                            early_stopping_patience=3,
                            early_stopping_threshold=0.001
                        )
                    ]
                    # Initialize Trainer from Hugging Face
                    trainer = Trainer(
                        model=model,
                        args=training_args,
                        train_dataset=train_dataset,
                        eval_dataset=val_dataset,
                        compute_metrics=compute_metrics,
                        callbacks=callbacks
                    )
                    # print training configuration summary and log to MLflow
                    print(f"\n{'~'*35}")
                    print("Starting training...")
                    start_time = time.time()
                    train_result = trainer.train()
                    training_time = time.time() - start_time
                    
                    mlflow.log_metric("train_loss", train_result.training_loss)
                    mlflow.log_metric("training_time_seconds", training_time)
                    print("Training completed\n")
                    
                    metrics = trainer.evaluate()
                    accuracy_val = metrics.get('eval_accuracy', 'N/A')
                    f1_val = metrics.get('eval_f1_macro', 'N/A')
                    loss_val = metrics.get('eval_loss', 'N/A')
                    
                    print(f"{'~'*35}")
                    print(f"Training completed successfully!")
                    if isinstance(accuracy_val, float):
                        print(f"  Accuracy: {accuracy_val:.4f}")
                        print(f"  F1-Macro: {f1_val:.4f}")
                        print(f"  Loss: {loss_val:.4f}")
                    print(f"{'~'*35}\n")
                    
                    mlflow.log_metric("eval_accuracy", accuracy_val)
                    mlflow.log_metric("eval_f1_macro", f1_val)
                    mlflow.log_metric("eval_loss", loss_val)
                    
                    try:
                        model_save_path = output_dir / "best_model"
                        trainer.save_model(str(model_save_path))
                        mlflow.log_artifacts(str(model_save_path), artifact_path="model")
                        print(f"Model saved to {model_save_path}")
                    except Exception as e:
                        print(f"Error saving model: {str(e)}")
                    
                    results_summary.append({
                        "augmentation": aug_name,
                        "accuracy": accuracy_val,
                        "f1_macro": f1_val,
                        "loss": loss_val
                    })
                    
                    if isinstance(accuracy_val, float) and accuracy_val > best_overall_val_acc:
                        best_overall_val_acc = accuracy_val
                        best_augmentation = aug_name

            except RuntimeError as e:
                print(f"\n RuntimeError: {str(e)}")
                traceback.print_exc()
                mlflow.log_param("error", str(e))
            except Exception as e:
                print(f"\n Unexpected error: {type(e).__name__}: {str(e)}")
                traceback.print_exc()
                mlflow.log_param("error", str(e))
                  
            finally:
                cleanup_training_objects(model=model, trainer=trainer)
                try:
                    del train_dataset, val_dataset, augmentation
                except:
                    pass
                cleanup_gpu_memory()
                mlflow.end_run()
                wandb.finish() 

        print("\n" + "~"*70)
        print("AUGMENTATION SEARCH - FINAL SUMMARY")
        print("~"*70 + "\n")
        
        if results_summary:
            for result in results_summary:
                print(f"Augmentation: {result['augmentation']}")
                if isinstance(result['accuracy'], float):
                    print(f"Accuracy: {result['accuracy']:.4f}")
                    print(f"F1-Macro: {result['f1_macro']:.4f}\n")
                    
            print("~"*70)
            if best_augmentation:
                print(f"Best augmentation set: {best_augmentation}")
                print(f"Best accuracy: {best_overall_val_acc:.4f}")
            print("~"*70 + "\n")
        else:
            print("Echec training\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n Program interrupted by user")
    except Exception as e:
        print(f"\n\n Fatal error: {str(e)}")
        traceback.print_exc()
    finally:
        print("\n Script finished")