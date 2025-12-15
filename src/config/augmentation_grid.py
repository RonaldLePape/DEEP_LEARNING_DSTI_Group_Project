AUGMENTATION_GRID = [
    {
        'name': 'No_Augmentation', # Original - no augmentation
        'v_flip_p': 0.0,
        'crop_p': 0.0,      
        'color_jitter_p': 0.0,
        'gaussian_blur_p': 0.0,
        'crop_resize_p': 0.0,
        'gaussian_noise_p': 0.0,
        'equalize_p': 0.0,
        'solarize_p': 0.0,
    },
    # {
    #     'name': 'B_aug', # Basic augmentation (baseline with vertical flip, color jitter and gaussian blur)
    #     'v_flip_p': 0.0,
    #     'crop_p': 0.0,         
    #     'color_jitter_p': 0.5,
    #     'gaussian_blur_p': 0.5,
    #     'gaussian_noise_p': 0.0,
    #     'equalize_p': 0.0,
    #     'solarize_p': 0.0,
    # },
   # REplace by BN_aug
   #{
   #     'name': 'N_aug', # Noise augmentation (adds gaussian noise to basic augmentation)
   #     'v_flip_p': 0.0,
   #     'crop_p': 0.0,         
   #     'color_jitter_p': 0.5,
   #     'gaussian_blur_p': 0.5,
   #     'gaussian_noise_p': 0.3,
   #     'equalize_p': 0.0,
   #     'solarize_p': 0.0,
   # },
    
   # These configurations are deleted for MobileNetV2_PlantDisease_AugmentationSearch2 run as MobileNetV2_PlantDisease_AugmentationSearch show a decreased score.   
   #{
   #   'name': 'E_aug', # Equalization augmentation (adds equalization to basic augmentation)
   #   'v_flip_p': 0.0,
   #   'crop_p': 0.0,         
   #   'color_jitter_p': 0.5,
   #   'gaussian_blur_p': 0.5,
   #   'gaussian_noise_p': 0.0,
   #   'equalize_p': 0.1,
   #   'solarize_p': 0.0,
   #},

   #{
   #    'name': 'S_aug', # Solarization augmentation (adds solarization to basic augmentation)
   #    'v_flip_p': 0.0,
   #    'crop_p': 0.0,         
   #    'color_jitter_p': 0.5,
   #    'gaussian_blur_p': 0.5,
   #    'gaussian_noise_p': 0.0,
   #   'equalize_p': 0.0,
   #    'solarize_p': 0.1,
   #},
   #{
   #    'name': 'F_aug', # Vertical Flip augmentation (adds vertical flip to basic augmentation)
   #    'v_flip_p': 0.3,
   #    'crop_p': 0.0,      
   #    'color_jitter_p': 0.5,
   #    'gaussian_blur_p': 0.5,
   #    'gaussian_noise_p': 0.0,
   #    'equalize_p': 0.0,
   #    'solarize_p': 0.0,
   #},
   #{
   #    'name': 'C_aug', # Crop augmentation (adds random resized crop to basic augmentation)
   #    'v_flip_p': 0.0,   
   #    'crop_p': 0.3,
   #    'color_jitter_p': 0.5,
   #    'gaussian_blur_p': 0.5,
   #    'gaussian_noise_p': 0.0,
   #    'equalize_p': 0.0,
   #    'solarize_p': 0.0,             
   #},

    # {
    #     'name': 'ALL_aug', # All_aug except equalize and solarize
    #     'v_flip_p': 0.2, # decrease for the MobileNetV2_PlantDisease_AugmentationSearch_2 run
    #     'crop_p': 0.2,   # decrease for the MobileNetV2_PlantDisease_AugmentationSearch_2 run    
    #     'color_jitter_p': 0.5,
    #     'gaussian_blur_p': 0.5,
    #     'gaussian_noise_p': 0.1,
    #     'equalize_p': 0.0,
    #     'solarize_p': 0.0,
    # },
    # {
    #    'name': 'ALLNoCrop_aug', # All_aug except equalize and solarize
    #    'v_flip_p': 0.2, # decrease for the MobileNetV2_PlantDisease_AugmentationSearch_2 run
    #    'crop_p': 0.0,   # decrease for the MobileNetV2_PlantDisease_AugmentationSearch_2 run    
    #    'color_jitter_p': 0.5,
    #    'gaussian_blur_p': 0.5,
    #    'gaussian_noise_p': 0.1,
    #    'equalize_p': 0.0,
    #    'solarize_p': 0.0,
    # },         
    {
        'name': 'Base_Augmentation', # Base augmentation
        'v_flip_p': 0.0,
        'crop_p': 0.0,         
        'color_jitter_p': 0.5,
        'gaussian_blur_p': 0.5,
        'gaussian_noise_p': 0.1,
        'equalize_p': 0.0,
        'solarize_p': 0.0,
    },
    {
        'name': 'Base_Geo_Augmentation', # Base augmentation plus Vertical Flip and Crop
        'v_flip_p': 0.2, 
        'crop_p': 0.2,   
        'color_jitter_p': 0.5,
        'gaussian_blur_p': 0.5,
        'gaussian_noise_p': 0.1,
        'equalize_p': 0.0,
        'solarize_p': 0.0,
    }   
]       

    
# Selected augmentation configurations for image processing
SELECTED_AUGMENTATION = [  
    {
        'name': 'Base_Geo_Augmentation', # Base augmentation plus Vertical Flip and Crop
        'v_flip_p': 0.2, 
        'crop_p': 0.2,   
        'color_jitter_p': 0.5,
        'gaussian_blur_p': 0.5,
        'gaussian_noise_p': 0.1,
        'equalize_p': 0.0,
        'solarize_p': 0.0,
    },
    # {
    #     'name': 'No_Augmentation', # Original - no augmentation
    #     'v_flip_p': 0.0,
    #     'crop_p': 0.0,      
    #     'color_jitter_p': 0.0,
    #     'gaussian_blur_p': 0.0,
    #     'crop_resize_p': 0.0,
    #     'gaussian_noise_p': 0.0,
    #     'equalize_p': 0.0,
    #     'solarize_p': 0.0,
    # }
]