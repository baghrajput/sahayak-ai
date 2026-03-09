"""
fix_dataset.py — Run this ONCE to fix your folder structure
Splits your disease folders into train (80%) and val (20%)
"""

import os
import shutil
import random

DATA_DIR = r"E:\Dileep\sahayak-ai-complete\sahayak-ai\data\plantvillage"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR   = os.path.join(DATA_DIR, "val")
SPLIT     = 0.8  # 80% train, 20% val

# Disease folders sitting directly in plantvillage
disease_folders = [
    f for f in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, f))
    and f not in ("train", "val", "PlantVillage")
]

print(f"Found {len(disease_folders)} disease classes")
print("Splitting into train/val...")

for disease in disease_folders:
    src = os.path.join(DATA_DIR, disease)
    images = [f for f in os.listdir(src) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(images)

    split_idx   = int(len(images) * SPLIT)
    train_imgs  = images[:split_idx]
    val_imgs    = images[split_idx:]

    # Create destination folders
    os.makedirs(os.path.join(TRAIN_DIR, disease), exist_ok=True)
    os.makedirs(os.path.join(VAL_DIR,   disease), exist_ok=True)

    # Copy images
    for img in train_imgs:
        shutil.copy2(os.path.join(src, img), os.path.join(TRAIN_DIR, disease, img))
    for img in val_imgs:
        shutil.copy2(os.path.join(src, img), os.path.join(VAL_DIR,   disease, img))

    print(f"  ✅ {disease}: {len(train_imgs)} train | {len(val_imgs)} val")

print("\n🎉 Done! Now run: python models/download_model.py")