from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression


class ProbabilityCalibrator:
    """Small serializable calibrator wrapping isotonic regression."""

    def __init__(self) -> None:
        self._iso: IsotonicRegression | None = None
        self._constant: float | None = None

    def fit(self, probabilities: NDArray[np.floating], y_true: NDArray[np.integer]) -> ProbabilityCalibrator:
        probs = np.asarray(probabilities, dtype=float).reshape(-1)
        y = np.asarray(y_true, dtype=int).reshape(-1)
        if probs.size == 0 or probs.shape != y.shape:
            raise ValueError("probabilities and y_true must be non-empty and the same length")
        unique = np.unique(y)
        if unique.size < 2:
            self._constant = float(y[0])
            self._iso = None
            return self
        self._constant = None
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self._iso.fit(probs, y)
        return self

    def transform(self, probabilities: NDArray[np.floating]) -> NDArray[np.float64]:
        probs = np.asarray(probabilities, dtype=float).reshape(-1)
        if self._constant is not None:
            raw = np.full(probs.shape, self._constant, dtype=float)
        elif self._iso is None:
            raw = probs
        else:
            raw = np.asarray(self._iso.predict(probs), dtype=float)
        return np.clip(raw, 1e-3, 1.0 - 1e-3)
