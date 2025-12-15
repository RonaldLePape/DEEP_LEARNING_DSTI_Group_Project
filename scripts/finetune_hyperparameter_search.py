# --- Standard Library Imports ---
import sys
import time
import warnings
import traceback
import tempfile
import shutil
from pathlib import Path

# --- Path Configuration ---
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# --- PyTorch Libraries ---
import torch
from torchvision.transforms import Normalize

# --- Hugging Face Transformers ---
from transformers import (
    Trainer, 
    TrainingArguments, 
    AutoModelForImageClassification, 
    AutoImageProcessor, 
    EarlyStoppingCallback
)

# --- Tracking & Logging ---
import mlflow
import wandb  

# --- Local Project ---
from src.config.augmentation_grid import SELECTED_AUGMENTATION
from src.config.hyperparameter_grid import HYPERPARAMETER_GRID
from src.models.kornia_augmentation import KorniaAugmentation
from src.datasets.dataset_loader import AugmentedDataset, ValDataset
from src.utils.training_utils import (
    set_seed, 
    compute_metrics, 
    cleanup_gpu_memory, 
    cleanup_training_objects
)

# --------------------------------------------------------

SEED = 42

# --------------------------------------------------------

def main():
    """Hyperparameter grid search with SELECTED augmentation"""
    
    set_seed(SEED)
    warnings.filterwarnings("ignore", category=FutureWarning)
    
    # MLflow setup
    mlflow.set_tracking_uri("http://15.188.12.237:5000")
    mlflow.set_experiment("MobileNetV2_PlantDisease_AugmentationSearch_test")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*70}")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"{'='*70}\n")
    
    IMAGENET_NORMALIZE = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    DATA_ROOT = "data/PlantVillage_preprocessed"
    MODEL_NAME = "google/mobilenet_v2_1.4_224"
    
    # --- Create Augmentation Pipeline ---
    print(f"{'~'*70}")
    print("STEP 1: Creating augmentation pipeline")
    print(f"{'~'*70}\n")
    
    aug_config = SELECTED_AUGMENTATION[0]
    aug_name = aug_config['name']
    print(f"Selected augmentation: {aug_name}")
    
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
        print(" Augmentation created\n")
    except Exception as e:
        print(f" Failed: {e}\n")
        return
    
    # --- load datasets ---
    print(f"{'~'*70}")
    print("STEP 2: Loading datasets")
    print(f"{'~'*70}\n")
    
    try:
        train_dataset = AugmentedDataset(f'{DATA_ROOT}/train', augmentation, IMAGENET_NORMALIZE, device=device)
        val_dataset = ValDataset(f'{DATA_ROOT}/val', IMAGENET_NORMALIZE)
        
        num_classes = len(train_dataset.class_to_idx)
        labels = sorted(train_dataset.class_to_idx, key=train_dataset.class_to_idx.get)
        label2id = {name: i for i, name in enumerate(labels)}
        id2label = {i: name for name, i in label2id.items()}
        
        print(f" Train: {len(train_dataset)}, Val: {len(val_dataset)}, Classes: {num_classes}\n")
    except Exception as e:
        print(f" Failed: {e}\n")
        return
    
    # --- Load Processor ---
    image_processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    # --- Hyperparameter Grid Search ---
    print(f"\n{'~'*70}")
    print(f"STEP 3: Hyperparameter Grid Search ({len(HYPERPARAMETER_GRID)} configs)")
    print(f"{'~'*70}\n")
    
    results_summary = []
    best_hyperparam = None
    best_f1 = 0
    
    
    with tempfile.TemporaryDirectory() as temp_root_dir: # Use temp directory to avoid permanent junk folders
        print(f"Using temporary directory for checkpoints: {temp_root_dir}")
        RESULTS_BASE_DIR = Path(temp_root_dir)

        for hp_idx, hp in enumerate(HYPERPARAMETER_GRID):
            
            run_id = f"hp_{hp_idx}_lr{hp['learning_rate']}_bs{hp['batch_size']}_wd{hp['weight_decay']}"
            output_dir = RESULTS_BASE_DIR / run_id
            output_dir.mkdir(exist_ok=True, parents=True)

            print(f"\n{'~'*70}")
            print(f"Config {hp_idx + 1}/{len(HYPERPARAMETER_GRID)}: {run_id}")
            print(f"{'~'*70}")
            print(f"  LR: {hp['learning_rate']}, BS: {hp['batch_size']}, "
                  f"Epochs: {hp['num_epochs']}, WD: {hp['weight_decay']}\n")
            
            model = None
            trainer = None
            
            try:
                with mlflow.start_run(run_name=run_id) as run:
                    
                    # --- W&B init ---
                    wandb.init(
                        entity="victor-coppin-dsti-biot",                    
                        project="MobileNetV2_PlantDisease_AugmentationSearch_final",
                        name=run_id,
                        reinit=True,
                        config={
                            "augmentation_name": aug_name,
                            **{k: v for k, v in aug_config.items() if k != 'name'},
                            **augmentation.fixed_params,
                            "learning_rate": hp['learning_rate'],
                            "batch_size": hp['batch_size'],
                            "num_epochs": hp['num_epochs'],
                            "weight_decay": hp['weight_decay'],
                            "model": MODEL_NAME
                        }
                    )
                    
                    mlflow.log_params({
                        "augmentation_name": aug_name,
                        "num_classes": num_classes,
                        **{k: v for k, v in aug_config.items() if k != 'name'},
                        **augmentation.fixed_params,
                        "learning_rate": hp['learning_rate'],
                        "batch_size": hp['batch_size'],
                        "num_epochs": hp['num_epochs'],
                        "weight_decay": hp['weight_decay'],
                        "device": str(device),
                        "model": MODEL_NAME,
                        "seed": SEED,
                        "train_samples": len(train_dataset),
                        "val_samples": len(val_dataset),
                    })
                    
                    model = AutoModelForImageClassification.from_pretrained(
                        MODEL_NAME,
                        num_labels=num_classes,
                        id2label=id2label,
                        label2id=label2id,
                        ignore_mismatched_sizes=True
                    ).to(device)
                    print("Model loaded\n")
                    
                    training_args = TrainingArguments(
                        output_dir=str(output_dir),
                        eval_strategy='epoch',
                        save_strategy='epoch',
                        learning_rate=hp['learning_rate'],
                        per_device_train_batch_size=hp['batch_size'],
                        per_device_eval_batch_size=hp['batch_size'],
                        num_train_epochs=hp['num_epochs'],
                        weight_decay=hp['weight_decay'],
                        warmup_ratio=0.1,
                        lr_scheduler_type='cosine',
                        load_best_model_at_end=True,
                        metric_for_best_model='f1_macro',
                        greater_is_better=True,
                        logging_steps=50,
                        save_total_limit=2,
                        seed=SEED,
                        remove_unused_columns=False,
                        report_to=["wandb"], 
                        run_name=run_id,
                        dataloader_num_workers=0,
                        dataloader_pin_memory=True,
                        fp16=False,
                        bf16=True if torch.cuda.is_available() else False
                    )
                    
                    callbacks = [
                        EarlyStoppingCallback(
                            early_stopping_patience=3,
                            early_stopping_threshold=0.0001
                        )
                    ]
                    
                    trainer = Trainer(
                        model=model,
                        args=training_args,
                        train_dataset=train_dataset,
                        eval_dataset=val_dataset,
                        compute_metrics=compute_metrics,
                        callbacks=callbacks
                    )
                    
                    print(f"{'~'*35}")
                    print("Training (warmup=10%, scheduler=cosine, early_stop=3)")
                    print(f"{'~'*35}\n")
                    
                    start_time = time.time()
                    train_result = trainer.train()
                    training_time = time.time() - start_time
                    
                    mlflow.log_metric("train_loss", train_result.training_loss)
                    mlflow.log_metric("training_time_min", training_time / 60)
                    print(f"\n Training: {training_time/60:.2f} min\n")
                    
                    metrics = trainer.evaluate()
                    acc = metrics.get('eval_accuracy', 'N/A')
                    f1 = metrics.get('eval_f1_macro', 'N/A')
                    loss = metrics.get('eval_loss', 'N/A')
                    
                    print(f"{'~'*35}")
                    print("Results:")
                    if isinstance(acc, float):
                        print(f"  Accuracy: {acc:.4f}")
                        print(f"  F1-Macro: {f1:.4f}")
                        print(f"  Loss: {loss:.4f}")
                    print(f"{'~'*35}\n")
                    
                    mlflow.log_metric("eval_accuracy", acc)
                    mlflow.log_metric("eval_f1_macro", f1)
                    mlflow.log_metric("eval_loss", loss)
                    
                    # --- Save & Register Model ---
                    model_path = output_dir / "best_model_mlflow"
                    if model_path.exists():
                        shutil.rmtree(model_path)
                    
                    # Save model locally
                    print("Saving model locally...")
                    mlflow.transformers.save_model(
                        transformers_model={"model": model, "image_processor": image_processor},
                        path=str(model_path),
                        task="image-classification"
                    )
                    
                    # Upload to MLflow S3 storage (as artifact)
                    print("Uploading artifacts to S3...")
                    mlflow.log_artifacts(str(model_path), artifact_path="model")
                    
                    # Register the model 
                    print("Registering model...")
                    model_uri = f"runs:/{run.info.run_id}/model"
                    mlflow.register_model(model_uri, "PlantVillage_Best_Model")
                    
                    print(f"Model successfully uploaded & registered\n")
                    
                    results_summary.append({
                        "config": run_id,
                        "lr": hp['learning_rate'],
                        "wd": hp['weight_decay'],
                        "acc": acc,
                        "f1": f1,
                        "time_min": training_time / 60
                    })
                    
                    if isinstance(f1, float) and f1 > best_f1:
                        best_f1 = f1
                        best_hyperparam = run_id
                    
            except Exception as e:
                print(f"\nError: {type(e).__name__}: {str(e)}")
                traceback.print_exc()
                mlflow.log_param("error", str(e))
            
            finally:
                cleanup_training_objects(model=model, trainer=trainer)
                cleanup_gpu_memory()
                mlflow.end_run()
                wandb.finish() 
    
    print("\n" + '~'*70)
    print("HYPERPARAMETER SEARCH - FINAL SUMMARY")
    print('~'*70 + "\n")
    
    if results_summary:
        for r in results_summary:
            print(f"{r['config']}")
            if isinstance(r['acc'], float):
                print(f"  Acc: {r['acc']:.4f}, F1: {r['f1']:.4f}, Time: {r['time_min']:.1f}min\n")
        
        print('~'*70)
        if best_hyperparam:
            print(f"Best: {best_hyperparam}")
            print(f"F1-Macro: {best_f1:.4f}")
        print('~'*70 + "\n")
    
    try:
        del train_dataset, val_dataset, augmentation
    except:
        pass
    cleanup_gpu_memory()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n Interrupted by user")
    except Exception as e:
        print(f"\n\n Fatal: {e}")
        traceback.print_exc()
    finally:
        print("\n Script finished") 