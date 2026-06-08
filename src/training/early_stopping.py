from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Monitor validation loss and stop training when it stops improving.

    Saves the best model checkpoint at checkpoint_path.
    Call after every validation epoch; returns True when training should stop.
    """

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 1e-5,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.counter = 0
        self.best_loss: Optional[float] = None
        self.best_epoch: int = 0
        self.stopped = False

    def __call__(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """Return True if training should stop."""
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            if self.checkpoint_path is not None:
                Path(self.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), self.checkpoint_path)
            return False

        self.counter += 1
        logger.debug(f"EarlyStopping counter: {self.counter}/{self.patience} "
                     f"(best={self.best_loss:.5f} at epoch {self.best_epoch})")
        if self.counter >= self.patience:
            self.stopped = True
            return True
        return False

    def load_best(self, model: nn.Module) -> None:
        """Restore the best saved weights into model."""
        if self.checkpoint_path and Path(self.checkpoint_path).exists():
            model.load_state_dict(
                torch.load(self.checkpoint_path, map_location="cpu")
            )
            logger.info(f"Loaded best weights from epoch {self.best_epoch} "
                        f"(val_loss={self.best_loss:.5f})")
