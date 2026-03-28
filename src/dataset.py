"""
Dataset collection, cleaning, labelling, and augmentation pipeline.
Enforces consistent annotation standards for high-quality ground truth data.
"""

import os
import shutil
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


# ── Constants ─────────────────────────────────────────────────────────────────

IMG_SIZE   = (128, 128)
MEAN       = [0.485, 0.456, 0.406]
STD        = [0.229, 0.224, 0.225]

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# ── Transforms ────────────────────────────────────────────────────────────────

def get_train_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])


def get_val_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


# ── Data Cleaning & Labelling ─────────────────────────────────────────────────

class DatasetCleaner:
    """
    Cleans and labels raw facial images.
    Enforces consistent annotation standards.
    """

    def __init__(self, raw_dir: str, processed_dir: str, min_face_size: int = 60):
        self.raw_dir       = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.min_face_size = min_face_size
        self.stats: Dict   = {"total": 0, "valid": 0, "rejected": 0, "reasons": {}}

    def process(self) -> Dict:
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        for person_dir in sorted(self.raw_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            out_dir = self.processed_dir / person_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)

            for img_path in person_dir.glob("*"):
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    continue
                self.stats["total"] += 1
                result = self._process_image(img_path, out_dir)
                if result:
                    self.stats["valid"] += 1
                else:
                    self.stats["rejected"] += 1

        print(f"[Dataset Cleaner] Total: {self.stats['total']} | "
              f"Valid: {self.stats['valid']} | "
              f"Rejected: {self.stats['rejected']}")
        return self.stats

    def _process_image(self, img_path: Path, out_dir: Path) -> bool:
        img = cv2.imread(str(img_path))
        if img is None:
            self._log_rejection("unreadable")
            return False

        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                              minSize=(self.min_face_size, self.min_face_size))
        if len(faces) == 0:
            self._log_rejection("no_face_detected")
            return False
        if len(faces) > 1:
            self._log_rejection("multiple_faces")
            return False

        x, y, w, h = faces[0]
        margin      = int(0.15 * max(w, h))
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(img.shape[1], x + w + margin)
        y2 = min(img.shape[0], y + h + margin)

        face_crop = img[y1:y2, x1:x2]
        face_crop = cv2.resize(face_crop, IMG_SIZE)

        # Blur / quality check
        laplacian_var = cv2.Laplacian(cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if laplacian_var < 50:
            self._log_rejection("blurry")
            return False

        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), face_crop)
        return True

    def _log_rejection(self, reason: str):
        self.stats["reasons"][reason] = self.stats["reasons"].get(reason, 0) + 1


# ── PyTorch Dataset ───────────────────────────────────────────────────────────

class FaceDataset(Dataset):
    """
    Custom face dataset loader with class-index mapping.
    Supports both labelled directory structure and flat list of (path, label) pairs.
    """

    def __init__(
        self,
        root_dir: str,
        transform: Optional[transforms.Compose] = None,
        phase: str = "train",
    ):
        self.root_dir  = Path(root_dir)
        self.transform = transform or (get_train_transforms() if phase == "train" else get_val_transforms())
        self.samples: List[Tuple[Path, int]] = []
        self.class_to_idx: Dict[str, int]    = {}

        self._load_samples()

    def _load_samples(self):
        classes = sorted(p.name for p in self.root_dir.iterdir() if p.is_dir())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

        for cls in classes:
            cls_dir = self.root_dir / cls
            for img_path in cls_dir.glob("*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((img_path, self.class_to_idx[cls]))

        print(f"[FaceDataset] {len(classes)} identities | {len(self.samples)} images")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    @property
    def num_classes(self) -> int:
        return len(self.class_to_idx)

    def idx_to_class(self) -> Dict[int, str]:
        return {v: k for k, v in self.class_to_idx.items()}


def build_dataloaders(
    processed_dir: str,
    batch_size: int = 32,
    val_split: float = 0.2,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, int]:
    """Build train/val DataLoaders with stratified split."""
    from sklearn.model_selection import train_test_split

    full_dataset = FaceDataset(processed_dir, transform=None)
    indices      = list(range(len(full_dataset)))
    labels       = [full_dataset.samples[i][1] for i in indices]

    train_idx, val_idx = train_test_split(
        indices, test_size=val_split, stratify=labels, random_state=42
    )

    train_set = torch.utils.data.Subset(full_dataset, train_idx)
    val_set   = torch.utils.data.Subset(full_dataset, val_idx)

    # Apply transforms
    train_set.dataset.transform = get_train_transforms()
    val_subset = FaceDataset(processed_dir, transform=get_val_transforms())
    val_subset = torch.utils.data.Subset(val_subset, val_idx)

    train_loader = DataLoader(train_set,   batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_subset,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, full_dataset.num_classes
