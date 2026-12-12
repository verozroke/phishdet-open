from __future__ import annotations

from collections.abc import Callable

from sklearn.base import ClassifierMixin

SEED = 42


def xgboost(seed: int = SEED, n_jobs: int = -1) -> ClassifierMixin:
    from xgboost import XGBClassifier

    return XGBClassifier(tree_method="hist", random_state=seed, n_jobs=n_jobs, eval_metric="logloss")


def lightgbm(seed: int = SEED, n_jobs: int = -1) -> ClassifierMixin:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbose=-1, deterministic=True, force_row_wise=True)


def catboost(seed: int = SEED, n_jobs: int = -1) -> ClassifierMixin:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(random_seed=seed, thread_count=n_jobs, verbose=0, allow_writing_files=False)


BOOSTERS: dict[str, Callable[[], ClassifierMixin]] = {
    "XGBoost": xgboost,
    "LightGBM": lightgbm,
    "CatBoost": catboost,
}
