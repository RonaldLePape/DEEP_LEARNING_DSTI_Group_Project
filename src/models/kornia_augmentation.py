import torch
import kornia.augmentation as K

# Kornia augmentation class
""""
Kornia is baseed on PyTorch and work like a layer in a neural network. 
Thus, we create a class that inherits from torch.nn.Module.
"""
class KorniaAugmentation(torch.nn.Module):
    """
    Geometric augmentations:
    After analyzing the PlantVillage dataset, we noted that the leaves in the dataset generally have an upright orientation, with several slight rotations.
    Althoug, kornia offfers a wide range of geometric augmentations, transformations such as Random Rotation or Affine produce black borders around the images 
    which can interfere with model training. To address this, we opted for transformations that did not introduce such artifacts, such as: 
    - Random Resized Crop acting as a zoom in;
    - Random Vertical Flip, this latter offering higher probabilities to better simulate natural variations in leaf orientation.

    Color augmentations:
    For color augmentations, we selected transformations that effectively simulate real-world variations in lighting and color conditions in the context of a farmer 
    capturing leaf images: 
    - color jitter could manage changes in brightness, contrast, saturation avoiding using each of this transformation one by one.
    - gaussian blur and noise help simulate different camera qualities and environmental conditions.
    - Equalize and Solarize are included to enhance contrast and simulate lighting effects, respectively.

    In order to avoid high combinatorics sets of augmentations to test, we decidee to implement as a baseline the vertical flip, crop and color jitter;
    And fixed their parameters to low values to avoid over-augmentation.
    Then we add other augmentations to see their impact on the model performance. 
    """

    def __init__(
            self,
            # Geometric augmentations
            v_flip_p=0.0, 
            crop_p=0.0,
            # Color augmentations
            color_jitter_p=0.0,
            gaussian_blur_p=0.0,
            gaussian_noise_p=0.0,
            equalize_p=0.0,
            solarize_p=0.0,
        ):
            super().__init__()
            
            # Define fixed parameters for augmentations
            # These parameters will be logged during the MLflow experiment tracking
            self.fixed_params = {
                "kornia_crop_scale": (0.8, 1.0),
                "kornia_crop_ratio": (1.0, 1.0),
                "kornia_brightness": 0.2,
                "kornia_contrast": 0.2,
                "kornia_saturation": 0.2,
                "kornia_hue": 0.1,
                "kornia_blur_kernel": (5, 5),
                "kornia_blur_sigma": (0.1, 2.0),
                "kornia_noise_mean": 0.0,
                "kornia_noise_std": 0.01,
                "kornia_solarize_threshold": 0.5
            }

            # Transformations sequence using Kornia's AugmentationSequential and based on the parameters above
            self.augment = K.AugmentationSequential(
                K.RandomVerticalFlip(p=v_flip_p),
                
                K.RandomResizedCrop(
                    size=(224, 224),
                    scale=self.fixed_params["kornia_crop_scale"], 
                    ratio=self.fixed_params["kornia_crop_ratio"],  
                    p=crop_p
                ),
                
                K.ColorJiggle(
                    brightness=self.fixed_params["kornia_brightness"], 
                    contrast=self.fixed_params["kornia_contrast"], 
                    saturation=self.fixed_params["kornia_saturation"], 
                    hue=self.fixed_params["kornia_hue"], 
                    p=color_jitter_p
                ),
                
                K.RandomGaussianBlur(
                    kernel_size=self.fixed_params["kornia_blur_kernel"], 
                    sigma=self.fixed_params["kornia_blur_sigma"], 
                    p=gaussian_blur_p
                ),
                
                K.RandomGaussianNoise(
                    mean=self.fixed_params["kornia_noise_mean"], 
                    std=self.fixed_params["kornia_noise_std"], 
                    p=gaussian_noise_p
                ),
                
                K.RandomEqualize(p=equalize_p),
                
                K.RandomSolarize(
                    thresholds=self.fixed_params["kornia_solarize_threshold"], 
                    p=solarize_p
                ),
            )

    def forward(self, x):
        return self.augment(x)