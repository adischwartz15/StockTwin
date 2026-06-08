from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.training.early_stopping import EarlyStopping
from src.training.utils import compute_class_weights, get_device

logger = logging.getLogger(__name__)

TrainingHistory = Dict[str, List[float]]


# ─── single epoch helpers ─────────────────────────────────────────────────────

def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    grad_clip: float = 1.0,
    training: bool = True,
) -> Tuple[float, float]:
    """Return (mean_loss, accuracy) for one epoch."""
    model.train() if training else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item() * len(y)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += len(y)

    return total_loss / total, correct / total


# ─── main PyTorch training loop ───────────────────────────────────────────────

def train_pytorch(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_labels: np.ndarray,
    num_epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    patience: int = 15,
    checkpoint_path: str = "outputs/checkpoints/best.pt",
    device_str: str = "auto",
    use_class_weights: bool = True,
) -> Tuple[nn.Module, TrainingHistory]:
    """
    Full training loop with:
      - weighted cross-entropy for class imbalance
      - AdamW optimiser
      - ReduceLROnPlateau scheduler
      - gradient clipping
      - early stopping + best-model checkpointing
    """
    device = get_device(device_str)
    model = model.to(device)

    # Class-weighted loss to handle imbalance
    if use_class_weights:
        cw = compute_class_weights(train_labels).to(device)
        criterion = nn.CrossEntropyLoss(weight=cw)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5,
                                  verbose=False)
    early_stopping = EarlyStopping(patience=patience, checkpoint_path=checkpoint_path)

    history: TrainingHistory = {
        "train_loss": [], "val_loss": [],
        "train_acc": [],  "val_acc": [],
        "lr": [],
    }

    logger.info(f"Training on {device}  |  {num_epochs} max epochs  |  "
                f"patience={patience}")
    t0 = time.time()

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_clip=grad_clip, training=True,
        )
        val_loss, val_acc = _run_epoch(
            model, val_loader, criterion, optimizer=None, device=device,
            training=False,
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:4d}/{num_epochs} | "
                f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
                f"val_loss={val_loss:.4f} acc={val_acc:.3f} | "
                f"lr={current_lr:.2e}"
            )

        if early_stopping(val_loss, model, epoch):
            logger.info(f"Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - t0
    logger.info(f"Training done in {elapsed:.1f}s — "
                f"best val_loss={early_stopping.best_loss:.5f} "
                f"at epoch {early_stopping.best_epoch}")

    # Restore best weights
    early_stopping.load_best(model)
    return model, history


# ─── sklearn wrapper ──────────────────────────────────────────────────────────

def train_sklearn(
    model,                       # LogisticRegressionClassifier
    train_dataset,               # StockWindowDataset
    val_dataset,                 # StockWindowDataset
) -> Tuple[Any, TrainingHistory]:
    """Fit an sklearn-style model and return dummy history for plotting."""
    X_train = np.stack(train_dataset._X)   # (N, seq_len, num_features)
    y_train = train_dataset.labels
    X_val   = np.stack(val_dataset._X)
    y_val   = val_dataset.labels

    logger.info(f"Fitting sklearn model on {len(X_train)} train samples")
    model.fit(X_train, y_train)

    train_preds = model.predict(X_train)
    val_preds   = model.predict(X_val)

    train_acc = float((train_preds == y_train).mean())
    val_acc   = float((val_preds   == y_val).mean())
    logger.info(f"LogisticRegression — train_acc={train_acc:.3f}  val_acc={val_acc:.3f}")

    # Return minimal history so downstream code works uniformly
    history: TrainingHistory = {
        "train_loss": [0.0],  "val_loss": [0.0],
        "train_acc":  [train_acc], "val_acc": [val_acc],
        "lr": [0.0],
    }
    return model, history


# ─── prediction helpers ───────────────────────────────────────────────────────

def predict_pytorch(
    model: nn.Module,
    loader: DataLoader,
    device_str: str = "auto",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (predictions, probabilities) arrays for the full loader."""
    device = get_device(device_str)
    model = model.to(device).eval()
    all_preds, all_probs = [], []

    with torch.no_grad():
        for X, _ in loader:
            X = X.to(device)
            logits = model(X)
            probs  = torch.softmax(logits, dim=1)
            preds  = probs.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_preds), np.concatenate(all_probs)


def predict_sklearn(
    model,
    dataset,
) -> Tuple[np.ndarray, np.ndarray]:
    X = np.stack(dataset._X)
    preds = model.predict(X)
    probs = model.predict_proba(X)
    return preds, probs
