import kornia.augmentation as K
from kornia.augmentation import AugmentationSequential
from torch import nn


class KorniaStressTest(nn.Module):
    """
    Kornia class to create an augmented test dataset for stress testing plant disease models.
    
    This class is built to handle several augmentation scenarios: soft, medium, and hard, with each level
    having explicitly defined transformation parameters to ensure true magnitude control.
    
    Notice that higher levels should match shooting in real and normal conditions. We apply the following policies: 
    - Smooth geometrical transformations: 
        - Affine which includes rotation, translation (to test if the leaf is not centered);
        - Vertical flip to present the apex down which is more natural;
        - RandomResizedCrop to zoom in and focus on the disease (maintains 224x224 output);
    - Smooth color transformation with jitter and blur to simulate shooting in real conditions;
    - JPEG compression to simulate real-world camera compression artifacts.
    
    Each augmentation level controls:
        - Transformation intensity: rotation degrees, translation range, scale range, blur sigma, color variation;
        - Probability: likelihood of applying each transformation (higher for more aggressive levels);
        
    Levels:
        - 'original': No augmentation (baseline testing)
        - 'soft': Minimal transformations with low probability (5° rotation, 0.05 translation, 0.3 probability)
        - 'medium': Moderate transformations with medium probability (10° rotation, 0.1 translation, 0.5 probability)
        - 'hard': Strong transformations with high probability (15° rotation, 0.15 translation, 0.7 probability)
    
    Note: Unlike RandAugment, this implementation uses explicit parameter control for each level,
    ensuring predictable and measurable stress testing conditions.
    """
    
    def __init__(self, level='soft', device='cuda'):
        super().__init__()
        self.level = level
        self.device = device
        
        # Define parameters per level 
        self.level_configs = {
            'original': None,
            
            'soft': {
                'affine_degrees': 5,
                'affine_translate': (0.05, 0.05),
                'affine_scale': (0.95, 1.05),
                'crop_scale': (0.9, 1.0),         
                'blur_sigma': (0.1, 0.5),
                'color_brightness': 0.1,
                'color_contrast': 0.1,
                'color_saturation': 0.1,
                'jpeg_quality': (85, 95), 
                'p': 0.3
            },
            
            'medium': {
                'affine_degrees': 10,
                'affine_translate': (0.1, 0.1),
                'affine_scale': (0.9, 1.1),
                'crop_scale': (0.8, 1.0),          
                'blur_sigma': (0.1, 1.5),
                'color_brightness': 0.2,
                'color_contrast': 0.2,
                'color_saturation': 0.2,
                'jpeg_quality': (75, 85),  
                'p': 0.5
            },
            
            'hard': {
                'affine_degrees': 15,
                'affine_translate': (0.15, 0.15),
                'affine_scale': (0.85, 1.15),
                'crop_scale': (0.7, 1.0),          
                'blur_sigma': (0.5, 2.0),
                'color_brightness': 0.3,
                'color_contrast': 0.3,
                'color_saturation': 0.3,
                'jpeg_quality': (75,85),  
                'p': 0.7
            }
        }
        
        # Validate level - augmentation parameters are defined by level thanks to the above dictionary
        if level not in self.level_configs:
            raise ValueError(f"Unknown level: {level}. Choose from {list(self.level_configs.keys())}")
        
        # Build augmentation pipeline
        if level == 'original':
            self.aug_pipeline = None  
        else:
            config = self.level_configs[level]
            
            # Build augmentation list
            aug_list = [
                K.RandomVerticalFlip(p=config['p']),
                
                K.RandomAffine(
                    degrees=config['affine_degrees'],
                    translate=config['affine_translate'],
                    scale=config['affine_scale'],
                    padding_mode='reflection',  # Avoid black borders during translation or rotation
                    p=config['p']
                ),
                
                K.RandomResizedCrop(
                    size=(224, 224),              
                    scale=config['crop_scale'],   
                    ratio=(1.0, 1.0),  # No distortion (default would be 0.75 to 1.33)             
                    p=config['p']
                ),
                
                K.RandomGaussianBlur(
                    kernel_size=(3, 3),
                    sigma=config['blur_sigma'],
                    p=config['p']
                ),
                
                K.ColorJitter(
                    brightness=config['color_brightness'],
                    contrast=config['color_contrast'],
                    saturation=config['color_saturation'],
                    hue=0.05,
                    p=config['p']
                ),
                K.RandomJPEG(jpeg_quality=config['jpeg_quality'],
                              p=config['p']
                )
            ]
            self.aug_pipeline = AugmentationSequential(
                *aug_list,  # list of all the transformation listed
                data_keys=["input"]
            )    

    
    def forward(self, images):
        if self.aug_pipeline is None:
            return images
        else:
            return self.aug_pipeline(images)
    
    def get_level_info(self):
        return {
            'level': self.level,
            'config': self.level_configs[self.level],
        }

