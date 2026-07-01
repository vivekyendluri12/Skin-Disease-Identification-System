"""
data_pipeline.py
Loads the Kaggle folder-based dataset (Acne/Carcinoma/Eczema/Keratosis/Milia/Rosacea).
Handles train/val/test splits, augmentation, weighted sampling, and 5-fold CV.
"""

import os, glob, numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold, train_test_split
from config import (CLASS_NAMES, CLASS_TO_IDX, IMG_SIZE, SEG_SIZE,
                    IMAGENET_MEAN, IMAGENET_STD, TRAIN_RATIO, VAL_RATIO,
                    TEST_RATIO, N_FOLDS, SEED, BATCH_SIZE, NUM_WORKERS, PIN_MEMORY)

# ── Augmentation pipelines ────────────────────────────────────────────────────

def get_transforms(train=True, size=IMG_SIZE):
    if train:
        return A.Compose([
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=30, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, p=0.5),
            A.CoarseDropout(max_holes=8, max_height=20, max_width=20,
                            fill_value=0, p=0.15),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(size, size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

# ── Dataset ───────────────────────────────────────────────────────────────────

class SkinDataset(Dataset):
    """
    Folder-based dataset.
    data_root/
        Acne/   img1.jpg ...
        Carcinoma/ ...
        ...
    """
    def __init__(self, samples, train=True):
        """
        samples: list of (image_path, label_int)
        """
        self.samples   = samples
        self.transform = get_transforms(train)

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = np.array(Image.open(path).convert("RGB"))
        aug = self.transform(image=img)
        return aug["image"], label

# ── Build samples from folder ─────────────────────────────────────────────────

def scan_dataset(data_root):
    """
    Returns list of (path, label_int) tuples by scanning class folders.
    Works whether the class folders are directly in data_root OR inside a
    single sub-folder (common with Kaggle zip structures).
    """
    samples = []
    # Check if class folders exist directly
    direct = [os.path.join(data_root, c) for c in CLASS_NAMES]
    if all(os.path.isdir(d) for d in direct):
        root = data_root
    else:
        # Try one level deeper
        subdirs = [os.path.join(data_root, d)
                   for d in os.listdir(data_root)
                   if os.path.isdir(os.path.join(data_root, d))]
        root = subdirs[0] if subdirs else data_root

    for cls in CLASS_NAMES:
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            print(f"  [WARNING] Class folder not found: {cls_dir}")
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for p in glob.glob(os.path.join(cls_dir, ext)):
                samples.append((p, CLASS_TO_IDX[cls]))

    if not samples:
        raise FileNotFoundError(
            f"No images found under {data_root}.\n"
            f"Expected sub-folders: {CLASS_NAMES}\n"
            f"Please check DATA_ROOT in config.py")

    print(f"  Scanned {len(samples)} images across {len(CLASS_NAMES)} classes")
    return samples

def get_labels(samples):
    return np.array([s[1] for s in samples])

# ── Train / Val / Test split ──────────────────────────────────────────────────

def split_dataset(samples, seed=SEED):
    labels = get_labels(samples)
    idx    = np.arange(len(samples))
    tr_idx, tmp_idx = train_test_split(idx, test_size=(VAL_RATIO+TEST_RATIO),
                                        stratify=labels, random_state=seed)
    val_frac = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    va_idx, te_idx = train_test_split(tmp_idx, test_size=(1-val_frac),
                                       stratify=labels[tmp_idx], random_state=seed)
    return tr_idx, va_idx, te_idx

# ── Weighted sampler ──────────────────────────────────────────────────────────

def make_sampler(labels):
    counts  = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(float)
    weights = 1.0 / (counts + 1e-8)
    sw      = weights[labels]
    return WeightedRandomSampler(torch.DoubleTensor(sw), len(sw), replacement=True)

# ── DataLoader builder ────────────────────────────────────────────────────────

def build_loaders(data_root, fold=0):
    """
    Returns (train_loader, val_loader, test_loader, all_samples, test_indices).
    Uses stratified 5-fold CV for train/val; test set is fixed 15%.
    """
    all_samples = scan_dataset(data_root)
    labels      = get_labels(all_samples)

    # Fixed test split (same across all folds)
    tr_va_idx, te_idx = train_test_split(
        np.arange(len(all_samples)), test_size=TEST_RATIO,
        stratify=labels, random_state=SEED)

    # K-fold on train+val portion
    skf    = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    splits = list(skf.split(tr_va_idx, labels[tr_va_idx]))
    rel_tr, rel_va = splits[fold]
    tr_idx = tr_va_idx[rel_tr]
    va_idx = tr_va_idx[rel_va]

    tr_samples = [all_samples[i] for i in tr_idx]
    va_samples = [all_samples[i] for i in va_idx]
    te_samples = [all_samples[i] for i in te_idx]

    tr_ds = SkinDataset(tr_samples, train=True)
    va_ds = SkinDataset(va_samples, train=False)
    te_ds = SkinDataset(te_samples, train=False)

    sampler    = make_sampler(get_labels(tr_samples))
    tr_loader  = DataLoader(tr_ds, batch_size=BATCH_SIZE, sampler=sampler,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    va_loader  = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    te_loader  = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    print(f"  Fold {fold} | Train: {len(tr_ds)} | Val: {len(va_ds)} | Test: {len(te_ds)}")
    return tr_loader, va_loader, te_loader, all_samples, te_idx
