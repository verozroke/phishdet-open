from __future__ import annotations

import numpy as np
import pytest

from src.models.boosters import BOOSTERS


@pytest.mark.parametrize("name", sorted(BOOSTERS))
def test_fit_predict_deterministic(name: str) -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    X = (rng.normal(size=(300, 5)) + y[:, None]).astype(np.float32)
    make = lambda: BOOSTERS[name]().set_params(**({"iterations": 50} if name == "CatBoost" else {"n_estimators": 50}))  # noqa: E731
    p1 = make().fit(X, y).predict_proba(X)[:, 1]
    p2 = make().fit(X, y).predict_proba(X)[:, 1]
    np.testing.assert_allclose(p1, p2)
    assert ((p1 >= 0) & (p1 <= 1)).all()
    assert ((p1 > 0.5) == y).mean() > 0.7
