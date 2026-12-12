from __future__ import annotations

import numpy as np
import pytest

from src.models.baselines import (
    TFIDF_PARAMS,
    decision_tree,
    gradient_boosting,
    random_forest,
    soft_vote,
    stacking_ab,
    tfidf_lr,
)


def toy(n: int = 240, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 4)) + y[:, None] * 0.8
    urls = np.array([f"http://{'login-verify' if yi else 'news'}{i}.ex{i % 30}.com/p{i}" for i, yi in enumerate(y)])
    groups = np.array([f"ex{i % 30}.com" for i in range(n)])
    return X, urls, y, groups


def test_legacy_hyperparameters() -> None:
    assert random_forest().n_estimators == 200 and random_forest().random_state == 42
    assert decision_tree().random_state == 42 and gradient_boosting().random_state == 42
    tf = tfidf_lr().named_steps["tfidf"]
    assert (tf.analyzer, tf.ngram_range, tf.min_df, tf.max_features) == ("char", (3, 5), 2, 300_000)
    assert TFIDF_PARAMS["lowercase"] is True
    assert tfidf_lr().named_steps["clf"].class_weight == "balanced"


def test_soft_vote() -> None:
    a, b = np.array([0.0, 1.0]), np.array([1.0, 1.0])
    assert soft_vote(a, b).tolist() == [0.5, 1.0]
    assert soft_vote(a, b, weights=(0.25, 0.75)).tolist() == [0.75, 1.0]
    with pytest.raises(ValueError):
        soft_vote(a, b, weights=(0.5, 0.6))


def test_stacking_shapes_range_and_determinism() -> None:
    X, urls, y, g = toy()
    tr, te = np.arange(180), np.arange(180, 240)

    def small_rf():
        return random_forest(n_jobs=1).set_params(n_estimators=20)

    def small_tfidf():
        return tfidf_lr().set_params(tfidf__min_df=1)

    kw = dict(make_a=small_rf, make_b=small_tfidf)
    r1 = stacking_ab(X[tr], urls[tr], y[tr], g[tr], X[te], urls[te], **kw)
    r2 = stacking_ab(X[tr], urls[tr], y[tr], g[tr], X[te], urls[te], **kw)
    assert r1.prob.shape == (60,) and ((0 <= r1.prob) & (r1.prob <= 1)).all()
    assert r1.oof_train.shape == (180, 2) and (r1.oof_train > 0).any(axis=0).all()
    np.testing.assert_allclose(r1.prob, r2.prob)
    assert r1.meta_coef.shape == (2,)


def test_stacking_precomputed_test_probs_match_refit() -> None:
    X, urls, y, g = toy()
    tr, te = np.arange(180), np.arange(180, 240)

    def small_rf():
        return random_forest(n_jobs=1).set_params(n_estimators=20)

    def small_tfidf():
        return tfidf_lr().set_params(tfidf__min_df=1)

    kw = dict(make_a=small_rf, make_b=small_tfidf)
    ref = stacking_ab(X[tr], urls[tr], y[tr], g[tr], X[te], urls[te], **kw)
    pa = small_rf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pb = small_tfidf().fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]
    fast = stacking_ab(X[tr], urls[tr], y[tr], g[tr], X[te], urls[te], test_prob_a=pa, test_prob_b=pb, **kw)
    np.testing.assert_allclose(fast.prob, ref.prob)
    np.testing.assert_allclose(fast.oof_train, ref.oof_train)


def test_stacking_rejects_wrong_length_test_probs() -> None:
    import pytest

    X, urls, y, g = toy()
    tr, te = np.arange(180), np.arange(180, 240)
    kw = dict(make_a=lambda: random_forest(n_jobs=1).set_params(n_estimators=5),
              make_b=lambda: tfidf_lr().set_params(tfidf__min_df=1))
    with pytest.raises(ValueError):
        stacking_ab(X[tr], urls[tr], y[tr], g[tr], X[te], urls[te], test_prob_a=np.zeros(3), test_prob_b=np.zeros(60), **kw)
