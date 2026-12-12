from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.splits import group_kfold_assignment
from src.experiments.synthetic import make_corpus
from src.features.mode_a import extended_matrix
from src.models.baselines import decision_tree, soft_vote, stacking_ab, tfidf_lr
from src.models.zoo import (ALL_MODELS, EnsembleSpec, combine, ensemble_specs, fit_predict, oof_probs,
                            required_base_models, stacking_branches)


def test_eleven_models() -> None:
    assert len(ALL_MODELS) == 11 and len(set(ALL_MODELS)) == 11


def test_required_and_branches() -> None:
    assert required_base_models(["Voting*"]) == ["CatBoost", "TFIDF_LR"]
    assert required_base_models(["Stacking", "DecisionTree"]) == ["DecisionTree", "RandomForest", "TFIDF_LR"]
    assert stacking_branches(["Voting", "Voting*"]) == []
    assert stacking_branches(["Stacking*"], star_booster="LightGBM") == ["LightGBM", "TFIDF_LR"]
    with pytest.raises(ValueError):
        required_base_models(["NoSuchModel"])
    with pytest.raises(ValueError):
        ensemble_specs("RandomForest")


def test_voting_is_soft_vote() -> None:
    pa, pb = np.array([0.2, 0.9]), np.array([0.6, 0.1])
    out = combine(ensemble_specs()["Voting"], {"RandomForest": pa, "TFIDF_LR": pb})
    np.testing.assert_allclose(out, soft_vote(pa, pb))


def test_stacking_needs_oof() -> None:
    with pytest.raises(ValueError):
        combine(ensemble_specs()["Stacking"], {"RandomForest": np.zeros(2), "TFIDF_LR": np.zeros(2)})


def test_stacking_equivalent_to_stacking_ab() -> None:
    df = make_corpus(phish_per_month=12, n_months=4)
    Xa = extended_matrix(df["url_canonical"].tolist(), df["etld1_icann"].tolist(),
                         df["is_platform_hosted"].tolist()).to_numpy()
    urls = df["url_canonical"].to_numpy()
    y = df["label"].to_numpy()
    g = df["etld1_private"].to_numpy()
    tr, te = np.arange(0, len(df), 2), np.arange(1, len(df), 2)
    ref = stacking_ab(Xa[tr], urls[tr], y[tr], g[tr], Xa[te], urls[te], make_a=decision_tree, make_b=tfidf_lr)
    inner = group_kfold_assignment(g[tr], n_splits=3, seed=42)
    oof = {"DecisionTree": oof_probs("DecisionTree", Xa[tr], y[tr], inner),
           "TFIDF_LR": oof_probs("TFIDF_LR", urls[tr], y[tr], inner)}
    probs = {"DecisionTree": fit_predict("DecisionTree", Xa[tr], y[tr], Xa[te]),
             "TFIDF_LR": fit_predict("TFIDF_LR", urls[tr], y[tr], urls[te])}
    out = combine(EnsembleSpec("S", "stacking", "DecisionTree"), probs, y_train=y[tr], oof=oof)
    np.testing.assert_allclose(out, ref.prob, atol=1e-10)
    np.testing.assert_allclose(np.column_stack([oof["DecisionTree"], oof["TFIDF_LR"]]), ref.oof_train, atol=1e-10)
