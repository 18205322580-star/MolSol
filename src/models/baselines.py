"""Model factories with explicit train-only preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MeanRegressor:
    """A deliberately boring baseline that learns only the training mean."""

    def fit(self, x, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.mean_, dtype=float)


@dataclass(frozen=True)
class ModelConfig:
    seed: int = 20260916
    n_jobs: int = 1
    n_estimators: int = 500


def _impute(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def build_model(name: str, config: ModelConfig = ModelConfig(), model_params: dict | None = None):
    name = name.lower()
    model_params = dict(model_params or {})
    if name == "mean":
        return MeanRegressor()
    if name == "ridge":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        )
    if name == "randomforest":
        return _impute(
            RandomForestRegressor(
                n_estimators=config.n_estimators,
                random_state=config.seed,
                n_jobs=config.n_jobs,
                max_features=1.0,
                min_samples_leaf=1,
            )
        )
    if name == "extratrees":
        return _impute(
            ExtraTreesRegressor(
                n_estimators=config.n_estimators,
                random_state=config.seed,
                n_jobs=config.n_jobs,
                max_features=1.0,
                min_samples_leaf=1,
            )
        )
    if name == "histgradientboosting":
        return _impute(
            HistGradientBoostingRegressor(
                max_iter=config.n_estimators,
                learning_rate=0.05,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=config.seed,
            )
        )
    if name == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise RuntimeError("CatBoost is not installed; install molsol[catboost]") from exc
        parameters = {
            "iterations": config.n_estimators,
            "depth": 8,
            "learning_rate": 0.05,
            "loss_function": "RMSE",
            "random_seed": config.seed,
            "thread_count": config.n_jobs,
            "verbose": False,
            "allow_writing_files": False,
        }
        parameters.update(model_params)
        return _impute(CatBoostRegressor(**parameters))
    raise ValueError(f"unknown model: {name}")
