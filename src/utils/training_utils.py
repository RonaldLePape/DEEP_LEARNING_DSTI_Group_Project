import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def set_seed(seed=42):
    import torch
    import random
    import os
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def cleanup_gpu_memory():
    import torch
    import gc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

def cleanup_training_objects(model=None, trainer=None):
    import gc
    if model:
        del model
    if trainer:
        del trainer
    cleanup_gpu_memory()

# --- THE FIXED METRIC FUNCTION ---
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    # Calculate metrics
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro")
    
    return {
        "accuracy": acc,
        "f1_macro": f1  
    }