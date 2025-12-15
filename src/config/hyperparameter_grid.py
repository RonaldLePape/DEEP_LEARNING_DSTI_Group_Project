# Default hyperparameter to select the best augmgentation set
DEFAULT_HYPERPARAMETER = [
    {
        'learning_rate': 2e-5,
        'batch_size': 64,
        'num_epochs': 10,
        'weight_decay': 0.01
    }
]

# Test hyperparameter grid for the selected augmentation set
# A dictionary defining hyperparametes grid for the fine-tuning process
# src/config/hyperparameter_grid.py


HYPERPARAMETER_GRID = [
    
    # {
    #     'learning_rate': 4e-5,  
    #     'batch_size': 128,
    #     'num_epochs': 20,
    #     'weight_decay': 0.008   
    # },
   {
        'learning_rate': 4e-5,  
        'batch_size': 128,
        'num_epochs': 1,
        'weight_decay': 0.012  
    }
    # ,{
    #     'learning_rate': 3e-5,  
    #     'batch_size': 128,
    #     'num_epochs': 20,
    #     'weight_decay': 0.01   
    # }
]

