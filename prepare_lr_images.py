"""
prepare_lr_images.py
Generates low-resolution (LR) versions of both training and validation images
for ESRGAN on the BDD100K dataset.
"""

import os
from PIL import Image
from tqdm import tqdm
from config_paths import get_dataset_paths

SCALE = 4  # downscale factor
paths = get_dataset_paths()

# Extract paths
HR_TRAIN = paths["train"]
LR_TRAIN = paths["train_lr"]
HR_VAL = paths["val"]
LR_VAL = paths["val_lr"]

def generate_lr_images(hr_dir, lr_dir):
    """Generate LR images for a given HR folder"""
    os.makedirs(lr_dir, exist_ok=True)
    hr_files = [f for f in os.listdir(hr_dir) if f.lower().endswith(('.jpg', '.png'))]
    print(f"\n🎞️ Generating LR images for: {hr_dir}")
    for img_name in tqdm(hr_files):
        hr_file = os.path.join(hr_dir, img_name)
        lr_file = os.path.join(lr_dir, img_name)
        if os.path.exists(lr_file):
            continue  # skip if already generated
        img = Image.open(hr_file).convert("RGB")
        w, h = img.size
        img.resize((w // SCALE, h // SCALE), Image.BICUBIC).save(lr_file)
    print(f"✅ LR images saved in: {lr_dir}")

if __name__ == "__main__":
    print("============================================")
    print("🪄 Generating LR datasets for ESRGAN training and validation")
    print("============================================")

    generate_lr_images(HR_TRAIN, LR_TRAIN)
    generate_lr_images(HR_VAL, LR_VAL)

    print("\n✅ All LR image generation complete!")
    print(f"📂 Train LR: {LR_TRAIN}")
    print(f"📂 Val LR:   {LR_VAL}")
