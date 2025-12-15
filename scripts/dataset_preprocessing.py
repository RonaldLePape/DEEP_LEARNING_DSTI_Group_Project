import os
import shutil  # Module to handle file operations such as moving files
from PIL import Image  # Module for image format conversion
import subprocess
import sys
import random
random.seed(42)  # Fix seed for reproducibility of the shuffling function


original_data = os.path.join("data", "PlantVillage")
preprocessed_data = os.path.join("data", "PlantVillage_preprocessed")  

def check_PlantVillage(dataset):
    # Function to check if the PlantVillage dataset exists and give the correct path
    return os.path.exists(dataset) and os.path.isdir(dataset)

# Check if the original dataset does not exist
if not check_PlantVillage(original_data):
    print(f"The specified dataset path does not exist: {original_data}")
    print("Do you want to download the PlantVillage dataset? Y/N")
    input_user = input().strip().upper()
    if input_user == 'Y':
        subprocess.run([sys.executable, "download_PlantVillage_dataset.py"])
        sys.exit("Please re-run the normalization script after the dataset has been downloaded.")
    else:
        sys.exit("Aborting: Dataset not found and not downloaded.")

# Parameters for split
splits = {'train': 0.7, 'val': 0.15, 'test': 0.15}

# Normalization, conversion to JPG and splitting in one loop
# First loop that goes through each folder in the original dataset, shuffles the images, and splits them 
for folder in sorted(os.listdir(original_data)):
    src_dir = os.path.join(original_data, folder)
    # List all images in .jpg, .jpeg, .png formats
    images = [fname for fname in sorted(os.listdir(src_dir)) if os.path.splitext(fname)[1].lower() in ['.jpg', '.jpeg', '.png']]
    random.shuffle(images)  # Shuffle for a randomly distributed split and reproducibility
    nbr = len(images) # total number of images in the dataset
    nbr_train = int(nbr * splits['train']) # multiply the number of images by the split ratio
    nbr_val = int(nbr * splits['val'])
    
    # Split 
    # After shuffling and defining the number of images for each split, we can create the splits as 
    # a dictionary of lists containing the imagesfor each split
    split_indices = {
        'train': images[:nbr_train],
        'val': images[nbr_train:nbr_train + nbr_val],
        'test': images[nbr_train + nbr_val:]
    }
    # Inner loop that loops over each key-values pair in the split_indices dictionary
    for split, split_files in split_indices.items():
        # Create destination directory 
        dst_dir = os.path.join(preprocessed_data, split, folder) # e.g., data/PlantVillage_preprocessed/train/
        os.makedirs(dst_dir, exist_ok=True)
        count = 1  # create unique index within each split/class
        for fname in split_files:
            ext = os.path.splitext(fname)[1].lower()  # extract and check the extension
            src_file = os.path.join(src_dir, fname)
            # Always write as jpg for consistency
            new_fname = f"{folder}_{split}_{count:06}.jpg"  # normalized filename with folder name, split, and 6 digit index
            dst_file = os.path.join(dst_dir, new_fname)
            if ext in ['.jpg', '.jpeg']:
                shutil.copy2(src_file, dst_file)
            else:  # convert PNG to JPG
                img = Image.open(src_file).convert('RGB')  # convert to RGB (for JPEG)
                img.save(dst_file, 'JPEG') 
            count += 1  # increment index for next file

print("Dataset has been normalized (naming, formats) and splited into train, validation and test sets.")


# =========================================================================================#
# To version and push the processed dataset to DVC remote (S3), run the following commands #
# in your terminal after running this script:                                              #
#                                                                                          #
# dvc add -f data/PlantVillage_preprocessed                                                #
# git add -f data/PlantVillage_preprocessed.dvc data/.gitignore                            #    
# git commit -m "Track/update preprocessed PlantVillage dataset"                           #
# git push                                                                                 #
# dvc push -v                                                                              #
# This will:                                                                               #  
# - Track the processed dataset with DVC                                                   #
# - Commit the DVC metafiles with Git                                                      #
# - Push the actual data files to the configured remote storage (e.g., S3)                 #    
# =========================================================================================#