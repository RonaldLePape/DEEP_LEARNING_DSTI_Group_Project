import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import random

DATA_PATH = "data/PlantVillage_preprocessed/train"
NUM_SAMPLES_PER_CLASS = 18
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def load_samples_per_class(data_path, num_samples=18):
    data_root = Path(data_path)
    classes = sorted([d for d in os.listdir(data_root) if os.path.isdir(data_root / d)])
    class_samples = {}
    for class_name in classes:
        image_files = [f for f in os.listdir(data_root / class_name)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if len(image_files) > 0:
            selected_samples = random.sample(image_files, min(num_samples, len(image_files)))
            class_samples[class_name] = [(data_root / class_name / img) for img in selected_samples]
    return class_samples

def visualize_classes(class_samples, num_samples=18):
    num_classes = len(class_samples)
    fig, axes = plt.subplots(num_classes, num_samples, figsize=(18, 2 * num_classes), dpi=100)
    fig.suptitle("PlantVillage_sample", fontsize=24, fontweight='bold', y=0.995)
    for row, (_, sample_paths) in enumerate(sorted(class_samples.items())):
        for col, img_path in enumerate(sample_paths):
            img = Image.open(img_path).convert('RGB')
            axes[row, col].imshow(img)
            axes[row, col].axis('off')
    plt.tight_layout()
    plt.show()
    fig.savefig("results/PlantVillage_sample.png", dpi=150, bbox_inches='tight')

def main():
    class_samples = load_samples_per_class(DATA_PATH, NUM_SAMPLES_PER_CLASS)
    visualize_classes(class_samples, NUM_SAMPLES_PER_CLASS)

if __name__ == "__main__":
    main()
