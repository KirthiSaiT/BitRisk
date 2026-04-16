"""
Training Pipeline — Deepfake Detector
======================================
Supports datasets:
  • FaceForensics++ (FF++)
  • DFDC (DeepFake Detection Challenge)
  • CelebDF-v2
  • Any folder organised as:
        data/
          real/  *.jpg / *.png
          fake/  *.jpg / *.png

Run:
    python train.py --data_dir ./data --epochs 20 --batch_size 32
"""

import os
import time
import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
from sklearn.metrics import roc_auc_score, classification_report
from torch.cuda.amp import GradScaler, autocast

from deepfake_detector import DeepfakeDetector, LightweightDeepfakeCNN

# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)
# ─────────────────────────────────────────────


# ═══════════════════════════════════════════════════════
#  Dataset
# ═══════════════════════════════════════════════════════
class DeepfakeDataset(Dataset):
    """
    Loads face-crop images from:
        root/real/*.{jpg,png}
        root/fake/*.{jpg,png}

    Labels: real=0  fake=1
    """

    IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, root: str, split: str = "train", img_size: int = 224,
                 val_fraction: float = 0.15, seed: int = 42):
        super().__init__()
        self.img_size = img_size
        self.transform = self._build_transform(split, img_size)

        real_dir = Path(root) / "real"
        fake_dir = Path(root) / "fake"
        assert real_dir.exists(), f"Missing: {real_dir}"
        assert fake_dir.exists(), f"Missing: {fake_dir}"

        real_files = self._collect(real_dir, label=0)
        fake_files = self._collect(fake_dir, label=1)
        all_files  = real_files + fake_files

        # Deterministic train / val split
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(all_files))
        cut = int(len(idx) * (1 - val_fraction))
        chosen = idx[:cut] if split == "train" else idx[cut:]

        self.samples = [all_files[i] for i in chosen]
        n_real = sum(1 for _, l in self.samples if l == 0)
        n_fake = sum(1 for _, l in self.samples if l == 1)
        log.info(f"[{split}] {len(self.samples)} samples | real={n_real}  fake={n_fake}")

    def _collect(self, folder: Path, label: int):
        return [
            (str(p), label)
            for p in folder.rglob("*")
            if p.suffix.lower() in self.IMG_EXTENSIONS
        ]

    @staticmethod
    def _build_transform(split: str, size: int):
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        if split == "train":
            return transforms.Compose([
                transforms.Resize((size + 16, size + 16)),
                transforms.RandomCrop(size),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                       saturation=0.2, hue=0.05),
                transforms.RandomRotation(10),
                transforms.RandomGrayscale(p=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
                transforms.RandomErasing(p=0.1),      # simulate occlusion
            ])
        else:
            return transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label

    # Compute per-sample weights for balanced sampling
    def get_sample_weights(self):
        labels = [l for _, l in self.samples]
        class_counts = np.bincount(labels)
        weights = 1.0 / class_counts[labels]
        return torch.FloatTensor(weights)


# ═══════════════════════════════════════════════════════
#  Training helpers
# ═══════════════════════════════════════════════════════
class FocalLoss(nn.Module):
    """
    Focal Loss — down-weights easy real/fake examples, focuses on hard ones.
    Useful when real/fake ratio is imbalanced.
    """
    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce   = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt   = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()


import torch.nn.functional as F   # already imported above, kept for clarity


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def __call__(self, val_loss: float):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


# ═══════════════════════════════════════════════════════
#  Trainer
# ═══════════════════════════════════════════════════════
class Trainer:

    def __init__(self, args):
        self.args   = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info(f"Device: {self.device}")

        # ── Dataset & Loaders ──────────────────────────────────────
        train_ds = DeepfakeDataset(args.data_dir, "train", args.img_size)
        val_ds   = DeepfakeDataset(args.data_dir, "val",   args.img_size)

        sampler = WeightedRandomSampler(
            train_ds.get_sample_weights(), len(train_ds), replacement=True
        )

        self.train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler,
            num_workers=args.workers, pin_memory=True
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True
        )

        # ── Model ──────────────────────────────────────────────────
        if args.lightweight:
            self.model = LightweightDeepfakeCNN(dropout=0.3).to(self.device)
            log.info("Using LightweightDeepfakeCNN")
        else:
            self.model = DeepfakeDetector(pretrained=True, dropout=0.4).to(self.device)
            log.info("Using DeepfakeDetector (EfficientNet-B0)")

        # ── Loss ───────────────────────────────────────────────────
        # class imbalance handling via focal loss
        self.criterion = FocalLoss(gamma=2.0)

        # ── Optimizer ──────────────────────────────────────────────
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=args.lr, weight_decay=1e-4
        )
        # Cosine schedule with warm restarts
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2
        )

        # ── Mixed precision ────────────────────────────────────────
        self.scaler = GradScaler(enabled=(str(self.device) == "cuda"))

        # ── Checkpointing ─────────────────────────────────────────
        self.ckpt_dir = Path(args.ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_auc = 0.0
        self.stopper  = EarlyStopping(patience=args.patience)

    # ── Single epoch ───────────────────────────────────────────────
    def _run_epoch(self, loader, training: bool):
        self.model.train(training)
        total_loss = 0.0
        all_labels, all_probs = [], []

        for imgs, labels in loader:
            imgs   = imgs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with autocast(enabled=(str(self.device) == "cuda")):
                logits = self.model(imgs)
                loss   = self.criterion(logits, labels)

            if training:
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                # Gradient clipping prevents exploding gradients
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            total_loss += loss.item() * imgs.size(0)
            probs = torch.softmax(logits.detach(), dim=1)[:, 1]
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        n      = len(loader.dataset)
        avg_loss = total_loss / n
        auc      = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
        preds    = (np.array(all_probs) >= 0.5).astype(int)
        report   = classification_report(all_labels, preds,
                                         target_names=["Real", "Fake"],
                                         output_dict=True, zero_division=0)
        return avg_loss, auc, report

    # ── Full training loop ─────────────────────────────────────────
    def train(self):
        log.info(f"Starting training for {self.args.epochs} epochs")
        for epoch in range(1, self.args.epochs + 1):
            t0 = time.time()

            train_loss, train_auc, _ = self._run_epoch(self.train_loader, training=True)
            self.scheduler.step()

            with torch.no_grad():
                val_loss, val_auc, report = self._run_epoch(self.val_loader, training=False)

            elapsed = time.time() - t0
            log.info(
                f"Epoch {epoch:03d}/{self.args.epochs} | "
                f"Train Loss={train_loss:.4f} AUC={train_auc:.4f} | "
                f"Val Loss={val_loss:.4f} AUC={val_auc:.4f} | "
                f"Fake F1={report['Fake']['f1-score']:.4f} | "
                f"LR={self.optimizer.param_groups[0]['lr']:.2e} | "
                f"Time={elapsed:.1f}s"
            )

            # Save best model
            if val_auc > self.best_auc:
                self.best_auc = val_auc
                self._save_checkpoint(epoch, val_auc)

            # Early stopping
            self.stopper(val_loss)
            if self.stopper.should_stop:
                log.info(f"Early stopping at epoch {epoch}")
                break

        log.info(f"Training complete. Best Val AUC = {self.best_auc:.4f}")

    def _save_checkpoint(self, epoch: int, auc: float):
        path = self.ckpt_dir / "best_deepfake_model.pt"
        torch.save({
            "epoch":       epoch,
            "auc":         auc,
            "model_state": self.model.state_dict(),
            "optimizer":   self.optimizer.state_dict(),
            "args":        vars(self.args),
        }, path)
        log.info(f"  ✓ Saved best model → {path}  (AUC={auc:.4f})")


# ═══════════════════════════════════════════════════════
#  Entry-point
# ═══════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(description="Train KYC Deepfake Detector")
    p.add_argument("--data_dir",     default="./data",         help="Root dir with real/ fake/ subdirs")
    p.add_argument("--ckpt_dir",     default="./checkpoints",  help="Where to save model checkpoints")
    p.add_argument("--epochs",       type=int,   default=30)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--img_size",     type=int,   default=224)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--workers",      type=int,   default=4)
    p.add_argument("--patience",     type=int,   default=7,    help="Early-stopping patience")
    p.add_argument("--lightweight",  action="store_true",      help="Use lightweight CPU-friendly CNN")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    Trainer(args).train()
