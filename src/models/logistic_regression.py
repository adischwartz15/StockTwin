from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight


class LogisticRegressionClassifier:
    """
    Scikit-learn LogisticRegression wrapped to accept the same
    (N, seq_len, num_features) input as the PyTorch models.

    The sequence window is flattened to a 1-D vector before fitting.
    This gives a strong linear baseline for the deep models to beat.
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        solver: str = "lbfgs",
        multi_class: str = "multinomial",
        random_state: int = 42,
    ) -> None:
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver=solver,
            multi_class=multi_class,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _flatten(X: np.ndarray) -> np.ndarray:
        """(N, seq_len, num_features) → (N, seq_len * num_features)."""
        return X.reshape(len(X), -1)

    # ── sklearn-like interface ────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionClassifier":
        self.model.fit(self._flatten(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self._flatten(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._flatten(X))

    # ── extra metadata ────────────────────────────────────────────────────

    @property
    def classes_(self) -> np.ndarray:
        return self.model.classes_
