from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.evaluation.splits import group_kfold_assignment, iter_folds

SEED = 42

TFIDF_PARAMS: dict[str, object] = {
    "analyzer": "char", "ngram_range": (3, 5), "min_df": 2, "max_features": 300_000, "lowercase": True,
}


def decision_tree(seed: int = SEED) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(random_state=seed)


def random_forest(seed: int = SEED, n_jobs: int = -1) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=n_jobs)


def gradient_boosting(seed: int = SEED) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(random_state=seed)


def tfidf_lr(seed: int = SEED) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),  # type: ignore[arg-type]
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        ]
    )


def meta_lr(seed: int = SEED) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)


MODE_A_MODELS: dict[str, Callable[[], ClassifierMixin]] = {
    "DecisionTree": decision_tree,
    "RandomForest": random_forest,
    "GradientBoosting": gradient_boosting,
}


def soft_vote(*probs: np.ndarray, weights: tuple[float, ...] | None = None) -> np.ndarray:
    w = np.full(len(probs), 1.0 / len(probs)) if weights is None else np.asarray(weights, float)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("weights must sum to 1")
    return np.sum([wi * np.asarray(p, float) for wi, p in zip(w, probs, strict=True)], axis=0)


@dataclass
class StackingResult:

    prob: np.ndarray
    oof_train: np.ndarray
    meta_coef: np.ndarray


def stacking_ab(
    Xa_train: np.ndarray, urls_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray,
    Xa_test: np.ndarray, urls_test: np.ndarray, *, n_inner: int = 3, seed: int = SEED,
    make_a: Callable[[], ClassifierMixin] = random_forest, make_b: Callable[[], Pipeline] = tfidf_lr,
    test_prob_a: np.ndarray | None = None, test_prob_b: np.ndarray | None = None,
) -> StackingResult:
    oof = np.zeros((len(y_train), 2))
    inner = group_kfold_assignment(groups_train, n_splits=n_inner, seed=seed)
    for _, tr, va in iter_folds(inner):
        a = make_a().fit(Xa_train[tr], y_train[tr])
        oof[va, 0] = a.predict_proba(Xa_train[va])[:, 1]
        del a
        b = make_b().fit(urls_train[tr], y_train[tr])
        oof[va, 1] = b.predict_proba(urls_train[va])[:, 1]
        del b
    meta = meta_lr(seed).fit(oof, y_train)
    if test_prob_a is None:
        a = make_a().fit(Xa_train, y_train)
        test_prob_a = a.predict_proba(Xa_test)[:, 1]
        del a
    if test_prob_b is None:
        b = make_b().fit(urls_train, y_train)
        test_prob_b = b.predict_proba(urls_test)[:, 1]
        del b
    if len(test_prob_a) != len(urls_test) or len(test_prob_b) != len(urls_test):
        raise ValueError("test_prob_a/test_prob_b length must match the test set")
    test_feats = np.column_stack([np.asarray(test_prob_a, float), np.asarray(test_prob_b, float)])
    return StackingResult(prob=meta.predict_proba(test_feats)[:, 1], oof_train=oof, meta_coef=meta.coef_.ravel())
