"""
Train character classifier: EfficientNet-B0 + ArcFace.
Reads training data from ./data/train/ (one subdirectory per character class).
"""
import os, json, glob, random, math
import numpy as np
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image
from tqdm import tqdm

# Config
DATA_ROOT = "./data/train"
OUTPUT_DIR = "./checkpoint/classification"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 128
EMBED_DIM = 512
BATCH_SIZE = 128
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
SEED = 42
PIN_MEMORY = True

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True


def build_dataset(data_root, min_samples=3):
    """Scan class subdirectories and build sample list."""
    id2char_path = os.path.join(data_root, "ID_to_chinese.json")
    id2char = {}
    if os.path.exists(id2char_path):
        with open(id2char_path, "r", encoding="utf-8") as f:
            id2char = json.load(f)

    all_entries = sorted(os.listdir(data_root))
    folder_names = [
        d for d in all_entries
        if os.path.isdir(os.path.join(data_root, d))
        and not d.endswith(".json")
    ]

    folder_to_index = {}
    class_counts = Counter()

    for folder in folder_names:
        folder_path = os.path.join(data_root, folder)
        images = []
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            images.extend(glob.glob(os.path.join(folder_path, ext)))
        images = sorted(images)
        if len(images) >= min_samples:
            idx = len(folder_to_index)
            folder_to_index[folder] = idx
            class_counts[idx] = len(images)

    num_classes = len(folder_to_index)
    print(f"Classes with >= {min_samples} samples: {num_classes}")

    samples = []
    for folder, cls_idx in folder_to_index.items():
        folder_path = os.path.join(data_root, folder)
        images = []
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            images.extend(glob.glob(os.path.join(folder_path, ext)))
        for img_path in sorted(images):
            samples.append((img_path, cls_idx))

    char_map = {}
    for folder, cls_idx in folder_to_index.items():
        first_id = folder.split("_")[0]
        char_map[cls_idx] = id2char.get(first_id.zfill(4), f"ID_{first_id}")

    print(f"Total samples: {len(samples)}")
    return samples, char_map, num_classes


class OBCDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=0)
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, label


class ArcFace(nn.Module):
    """ArcFace: Additive Angular Margin Loss."""
    def __init__(self, embedding_dim, num_classes, s=30.0, m=0.50):
        super().__init__()
        self.s = s
        self.m = m
        self.W = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_normal_(self.W)

    def forward(self, x, labels=None):
        x = F.normalize(x, dim=1)
        W = F.normalize(self.W, dim=1)
        cosine = F.linear(x, W)
        if labels is not None and self.training:
            theta = torch.acos(torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7))
            target_logits = torch.cos(theta + self.m)
            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
            output = cosine * (1 - one_hot) + target_logits * one_hot
            output *= self.s
            return output
        else:
            return cosine * self.s


class OBCModel(nn.Module):
    def __init__(self, num_classes, embedding_dim=512, dropout=0.2):
        super().__init__()
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.embedding = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1280, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.arcface = ArcFace(embedding_dim, num_classes)

    def forward(self, x, labels=None):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        embedding = self.embedding(x)
        logits = self.arcface(embedding, labels)
        return logits


def train():
    samples, char_map, num_classes = build_dataset(DATA_ROOT, min_samples=3)

    from sklearn.model_selection import train_test_split
    labels = [s[1] for s in samples]
    train_samples, val_samples = train_test_split(
        samples, test_size=0.15, random_state=SEED, stratify=labels
    )
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}")

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = OBCDataset(train_samples, train_transform)
    val_dataset = OBCDataset(val_samples, val_transform)

    train_labels = [s[1] for s in train_samples]
    train_class_counts = Counter(train_labels)
    weights = [1.0 / train_class_counts[l] for l in train_labels]
    sampler = WeightedRandomSampler(weights, len(train_labels), replacement=True)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = OBCModel(num_classes, embedding_dim=EMBED_DIM).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]")
        for images, labels_batch in loop:
            images = images.to(device, non_blocking=True)
            labels_batch = labels_batch.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(images, labels_batch)
            loss = F.cross_entropy(logits, labels_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            _, preds = torch.max(logits, 1)
            train_correct += (preds == labels_batch).sum().item()
            train_total += images.size(0)
            loop.set_postfix(loss=loss.item())
        train_acc = train_correct / train_total

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels_batch in val_loader:
                images = images.to(device, non_blocking=True)
                labels_batch = labels_batch.to(device, non_blocking=True)
                logits = model(images)
                loss = F.cross_entropy(logits, labels_batch)
                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(logits, 1)
                val_correct += (preds == labels_batch).sum().item()
                val_total += images.size(0)
        val_acc = val_correct / val_total

        scheduler.step()
        print(f"Epoch {epoch:2d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        ckpt_path = os.path.join(OUTPUT_DIR, f"checkpoint_epoch{epoch:02d}.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_acc": val_acc,
            "char_map": char_map,
            "num_classes": num_classes,
            "embedding_dim": EMBED_DIM,
        }, ckpt_path)

        if val_acc > best_acc:
            best_acc = val_acc
            best_path = os.path.join(OUTPUT_DIR, "best_cls.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "char_map": char_map,
                "num_classes": num_classes,
                "embedding_dim": EMBED_DIM,
            }, best_path)
            print(f"  ** New best model saved (acc: {val_acc:.4f})")

    print(f"Training complete! Best val acc: {best_acc:.4f}")


if __name__ == "__main__":
    train()
