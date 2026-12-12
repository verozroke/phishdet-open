from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.base import ClassifierMixin

from src.evaluation.splits import iter_folds
from src.models.baselines import SEED, decision_tree, gradient_boosting, meta_lr, random_forest, soft_vote, tfidf_lr
from src.models.boosters import catboost, lightgbm, xgboost

Branch = Literal["A", "B"]

BASE_MODELS: dict[str, tuple[Branch, Callable[..., ClassifierMixin]]] = {
    "DecisionTree": ("A", decision_tree),
    "RandomForest": ("A", random_forest),
    "GradientBoosting": ("A", gradient_boosting),
    "XGBoost": ("A", xgboost),
    "LightGBM": ("A", lightgbm),
    "CatBoost": ("A", catboost),
    "TFIDF_LR": ("B", tfidf_lr),
}
BOOSTER_NAMES: tuple[str, ...] = ("XGBoost", "LightGBM", "CatBoost")
ENSEMBLE_NAMES: tuple[str, ...] = ("Voting", "Voting*", "Stacking", "Stacking*")
ALL_MODELS: tuple[str, ...] = (*BASE_MODELS, *ENSEMBLE_NAMES)


@dataclass(frozen=True, slots=True)
class EnsembleSpec:

    name: str
    kind: Literal["voting", "stacking"]
    branch_a: str
    branch_b: str = "TFIDF_LR"
    weights: tuple[float, float] = (0.5, 0.5)


def ensemble_specs(star_booster: str = "CatBoost") -> dict[str, EnsembleSpec]:
    if star_booster not in BOOSTER_NAMES:
        raise ValueError(f"star_booster must be one of {BOOSTER_NAMES}")
    return {
        "Voting": EnsembleSpec("Voting", "voting", "RandomForest"),
        "Voting*": EnsembleSpec("Voting*", "voting", star_booster),
        "Stacking": EnsembleSpec("Stacking", "stacking", "RandomForest"),
        "Stacking*": EnsembleSpec("Stacking*", "stacking", star_booster),
    }


def required_base_models(models: list[str] | tuple[str, ...], star_booster: str = "CatBoost") -> list[str]:
    unknown = set(models) - set(ALL_MODELS)
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")
    specs = ensemble_specs(star_booster)
    need = {m for m in models if m in BASE_MODELS}
    for m in models:
        if m in specs:
            need |= {specs[m].branch_a, specs[m].branch_b}
    return [m for m in BASE_MODELS if m in need]


def stacking_branches(models: list[str] | tuple[str, ...], star_booster: str = "CatBoost") -> list[str]:
    specs = ensemble_specs(star_booster)
    need: set[str] = set()
    for m in models:
        if m in specs and specs[m].kind == "stacking":
            need |= {specs[m].branch_a, specs[m].branch_b}
    return [m for m in BASE_MODELS if m in need]


def make_base(name: str, seed: int = SEED, n_jobs: int = -1) -> ClassifierMixin:
    _, factory = BASE_MODELS[name]
    if name in ("RandomForest", *BOOSTER_NAMES):
        return factory(seed=seed, n_jobs=n_jobs)
    return factory(seed=seed)


def fit_predict(name: str, X_train: object, y_train: np.ndarray, X_test: object, *, seed: int = SEED,
                n_jobs: int = -1) -> np.ndarray:
    model = make_base(name, seed, n_jobs).fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


def oof_probs(name: str, X_train: object, y_train: np.ndarray, inner_fold: np.ndarray, *, seed: int = SEED,
              n_jobs: int = -1) -> np.ndarray:
    oof = np.zeros(len(y_train), dtype=float)
    for _, tr, va in iter_folds(inner_fold):
        Xtr = X_train[tr]  # type: ignore[index]
        Xva = X_train[va]  # type: ignore[index]
        oof[va] = fit_predict(name, Xtr, y_train[tr], Xva, seed=seed, n_jobs=n_jobs)
    return oof


def combine(spec: EnsembleSpec, test_probs: dict[str, np.ndarray], *, y_train: np.ndarray | None = None,
            oof: dict[str, np.ndarray] | None = None, seed: int = SEED) -> np.ndarray:
    pa, pb = test_probs[spec.branch_a], test_probs[spec.branch_b]
    if spec.kind == "voting":
        return soft_vote(pa, pb, weights=spec.weights)
    if y_train is None or oof is None:
        raise ValueError("stacking needs y_train and out-of-fold probabilities")
    meta = meta_lr(seed).fit(np.column_stack([oof[spec.branch_a], oof[spec.branch_b]]), y_train)
    return meta.predict_proba(np.column_stack([pa, pb]))[:, 1]
