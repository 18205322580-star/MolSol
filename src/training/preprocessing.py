"""Fold-local preprocessing; fit statistics never inspect validation/test rows."""

from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class TrainOnlyNumericNormalizer:
    def __init__(self, *, scale: bool = True):
        self.scale = scale
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler() if scale else None

    def fit(self, x: np.ndarray) -> "TrainOnlyNumericNormalizer":
        transformed = self.imputer.fit_transform(x)
        if self.scaler is not None:
            self.scaler.fit(transformed)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        transformed = self.imputer.transform(x)
        if self.scaler is not None:
            transformed = self.scaler.transform(transformed)
        return transformed

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        self.fit(x)
        return self.transform(x)

