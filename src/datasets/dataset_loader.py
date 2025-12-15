# ----------------------------------------------------------------------------------------------------#
# This script defines two dataset classes for loading and processing images:                          #
# - AugmentedDataset: A dataset class that applies Kornia augmentations and normalization on GPU      #
# - ValDataset: A dataset class for validation without augmentations.                                 #
# ----------------------------------------------------------------------------------------------------#

import os
import torch
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor, Resize
from PIL import Image


# ---- Class AugmentedDataset ---- #
class AugmentedDataset(Dataset):
    """
    Dataset class designed for Training with on-the-fly augmentation.
    Supports both CPU and GPU processing. 
    ARCHITECTURE:
    1. Load image from disk (CPU)
       (Note : need to load on the disk first : dataset_loader.py then dataset_preprocessing.py).
    2. Resizes them to the model's input size ===> ImageNet (224x224).
    3. Move to target device (CPU/GPU)
    4. Applies Kornia augmentations (based on the augmentation_grid.py).
    5. Return to CPU for DataLoader batching
    """
    
    def __init__(self, root_dir, augmentation, normalize_params, device=None):
        """
        Args:
            root_dir (str): Path to the dataset "data/PlantVillage_preprocessed/"
            augmentation: KorniaAugmentation(): Kornia augmentation module.
            normalize_params: IMAGENET_NORMALIZE
            device: by default None (CPU). Can be set to GPU if available. 
        """
        self.root_dir = root_dir
        self.augmentation = augmentation
        self.normalize = normalize_params
        
        # Device setup
        self.device = device if device is not None else torch.device('cpu')
        
        self.to_tensor = ToTensor()
        self.resize = Resize((224, 224))
        
        self.samples = []
        self.class_to_idx = {}
        self._load_samples()
    
    def _load_samples(self):
        classes = sorted([d for d in os.listdir(self.root_dir) 
                          if os.path.isdir(os.path.join(self.root_dir, d))])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
        
        # Loop through classes and gather all image paths and labels
        for class_name in classes:
            class_dir = os.path.join(self.root_dir, class_name)
            class_idx = self.class_to_idx[class_name]
            
            # Our preprocessing script guarantees all files are .jpg, 
            # but we keep other extensions for robustness.
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append((img_path, class_idx))
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            # convert to RGB for security to match MobileNetV2 input [Batch, 3, Height, Width] ===> 3 means RGB
            image = Image.open(img_path).convert('RGB')
            image = self.resize(image)
            image = self.to_tensor(image)
            
            # Kornia augmentations expect a batch dimension, this unsqueeze is a trick to make it believe 
            # it works on a batch even if it's a single image
            image = image.unsqueeze(0) 

            # Move to device (CPU/GPU)
            image = image.to(self.device)

            # Apply augmentations
            image = self.augmentation(image)

            # Return to single image by removing the batch dimension
            image = image.squeeze(0) 
            image = torch.clamp(image, 0.0, 1.0)
            image = self.normalize(image)
            
            # Return to CPU for DataLoader batching
            # Note: HuggingFace DataLoader works on CPU tensors so we should send back image after 
            # augmentations to CPU if it was on GPU
            if image.device.type != 'cpu':
                image = image.cpu()
            
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = torch.zeros(3, 224, 224)
            image = self.normalize(image)
        
        return {'pixel_values': image, 'labels': label}


# ---- Class ValDataset ---- #

class ValDataset(Dataset):
    # There are no kornia/ complex transformations that need GPU on the validation dataset.
    # Therefore, we perform all the steps from AugmentedDataset to match the model requirements
    # but without augmentations. 
    
    def __init__(self, root_dir, normalize_params):
        self.root_dir = root_dir
        self.normalize = normalize_params
        self.to_tensor = ToTensor()
        self.resize = Resize((224, 224))
        
        self.samples = []
        self.class_to_idx = {}
        self._load_samples()
    
    def _load_samples(self):
        classes = sorted([d for d in os.listdir(self.root_dir) 
                          if os.path.isdir(os.path.join(self.root_dir, d))])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
        
        for class_name in classes:
            class_dir = os.path.join(self.root_dir, class_name)
            class_idx = self.class_to_idx[class_name]
            
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append((img_path, class_idx))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.resize(image)
            image = self.to_tensor(image)
            image = self.normalize(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = torch.zeros(3, 224, 224)
            image = self.normalize(image)
        
        return {'pixel_values': image, 'labels': label}