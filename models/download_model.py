"""
download_model.py
Downloads and fine-tunes ResNet-50 on PlantVillage dataset
Run this ONCE before launching the app:  python models/download_model.py
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR   = "./data/plantvillage"
MODEL_OUT  = "./models/crop_disease_model.pth"
BATCH_SIZE = 32
EPOCHS     = 10
LR         = 1e-4
NUM_CLASSES= 38   # PlantVillage has 38 classes

print("=" * 60)
print("  SAHAYAK AI — Crop Disease Model Setup")
print("=" * 60)
print(f"  Device : {DEVICE}")
print(f"  Epochs : {EPOCHS}")
print(f"  Output : {MODEL_OUT}")
print("=" * 60)


def download_dataset():
    """Instructions to download PlantVillage dataset."""
    if os.path.exists(DATA_DIR):
        print(f"✅ Dataset found at {DATA_DIR}")
        return True

    print("""
╔══════════════════════════════════════════════════════════╗
║  STEP 1: Download PlantVillage Dataset (Free)            ║
╠══════════════════════════════════════════════════════════╣
║  1. Go to: https://www.kaggle.com/datasets/              ║
║            emmarex/plantdisease                          ║
║  2. Download and unzip                                   ║
║  3. Place in: ./data/plantvillage/                       ║
║                                                          ║
║  Structure:                                              ║
║  data/plantvillage/                                      ║
║    train/ [each disease as subfolder]                    ║
║    val/   [each disease as subfolder]                    ║
╚══════════════════════════════════════════════════════════╝
    """)
    return False


def train_model():
    """Fine-tune ResNet-50 on PlantVillage for crop disease detection."""

    if not download_dataset():
        sys.exit(1)

    # ── Transforms ────────────────────────────────────────
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # ── Datasets ──────────────────────────────────────────
    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf)
    val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"),   transform=val_tf)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    print(f"📊 Training on {len(train_ds)} images, {len(train_ds.classes)} classes")

    # ── Model ─────────────────────────────────────────────
    model = models.resnet50(pretrained=True)
    # Freeze early layers
    for param in list(model.parameters())[:-30]:
        param.requires_grad = False
    # Replace head
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, len(train_ds.classes))
    )
    model = model.to(DEVICE)

    # ── Training ──────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        train_correct = train_total = 0
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            train_correct += (out.argmax(1) == labels).sum().item()
            train_total   += labels.size(0)

        # Validate
        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for imgs, labels in val_dl:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out = model(imgs)
                val_correct += (out.argmax(1) == labels).sum().item()
                val_total   += labels.size(0)

        train_acc = 100 * train_correct / train_total
        val_acc   = 100 * val_correct   / val_total
        print(f"Epoch [{epoch:02d}/{EPOCHS}] Train: {train_acc:.1f}% | Val: {val_acc:.1f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs("./models", exist_ok=True)
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"  ✅ Saved best model (Val: {val_acc:.1f}%)")

        scheduler.step()

    print(f"\n🏆 Training complete! Best accuracy: {best_acc:.1f}%")
    print(f"📦 Model saved: {MODEL_OUT}")


if __name__ == "__main__":
    train_model()
