from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.analysis.paper2_explain import (error_table, group_metrics, oriented_auc, shap_direction, subgroups,
                                         tfidf_top_ngrams, univariate_table)


def test_oriented_auc_direction() -> None:
    y = np.array([0, 0, 1, 1])
    assert oriented_auc(y, np.array([1.0, 2.0, 3.0, 4.0])) == (1.0, 1)
    assert oriented_auc(y, np.array([4.0, 3.0, 2.0, 1.0])) == (1.0, -1)
    assert oriented_auc(y, np.zeros(4)) == (0.5, 0)


def test_univariate_table_sorted_and_means() -> None:
    y = np.array([0, 0, 1, 1])
    X = pd.DataFrame({"weak": [1.0, 2.0, 2.0, 1.0], "strong": [0.0, 0.0, 5.0, 5.0]})
    t = univariate_table(X, y)
    assert t["feature"].tolist() == ["strong", "weak"]
    assert t.loc[0, "mean_phishing"] == 5.0 and t.loc[0, "mean_benign"] == 0.0


def test_shap_direction_sign() -> None:
    v = np.array([1.0, 2.0, 3.0])
    assert shap_direction(v, np.array([0.1, 0.2, 0.3])) == pytest.approx(1.0)
    assert shap_direction(v, np.array([0.3, 0.2, 0.1])) == pytest.approx(-1.0)
    assert shap_direction(np.ones(3), np.array([0.1, 0.2, 0.3])) == 0.0


def test_group_metrics_recall_and_fpr() -> None:
    y = np.array([1, 1, 0, 0, 1])
    pred = np.array([True, False, True, False, True])
    mask = np.array([True, True, True, True, False])
    m = group_metrics(y, pred, mask)
    assert m == {"n_phishing": 2, "n_benign": 2, "recall": 0.5, "fpr": 0.5, "n_missed": 1, "n_false_pos": 1}
    assert np.isnan(group_metrics(y, pred, np.array([False, False, True, True, False]))["recall"])


def test_subgroups_tld_absent_in_benign() -> None:
    df = pd.DataFrame({"host": ["a.com", "b.xyz", "c.com"], "label": [0, 1, 1],
                       "url_canonical": ["https://a.com/", "http://b.xyz/", "https://c.com/x"]})
    X = pd.DataFrame({"is_platform_hosted": [0.0, 1.0, 0.0], "is_homepage": [1.0, 1.0, 0.0],
                      "brand_in_subdomain": [0.0, 0.0, 1.0], "brand_in_path": [0.0, 0.0, 0.0],
                      "brand_in_registered": [0.0, 0.0, 0.0], "n_subdomain_levels": [0.0, 2.0, 0.0],
                      "url_length": [15.0, 13.0, 120.0]})
    g = subgroups(df, X)
    assert g["tld_absent_in_benign"].tolist() == [False, True, False]
    assert g["https"].tolist() == [True, False, True]
    assert g["brand_token"].tolist() == [False, False, True]
    assert g["url_length_ge100"].tolist() == [False, False, True]
    assert g["own_https_no_brand"].tolist() == [True, False, False]
    assert g["platform_or_brand"].tolist() == [False, True, True]


def test_error_table_shares(tmp_path) -> None:
    df = pd.DataFrame({"host": ["a.com", "b.xyz", "c.com", "d.com"], "label": [0, 1, 1, 1],
                       "url_canonical": ["https://a.com/", "http://b.xyz/", "https://c.com/x", "https://d.com/"]})
    X = pd.DataFrame({"is_platform_hosted": [0.0, 1.0, 0.0, 0.0], "is_homepage": [1.0, 1.0, 0.0, 1.0],
                      "brand_in_subdomain": [0.0, 0.0, 0.0, 0.0], "brand_in_path": [0.0] * 4,
                      "brand_in_registered": [0.0] * 4, "n_subdomain_levels": [0.0] * 4,
                      "url_length": [15.0, 13.0, 16.0, 14.0]})
    for f, idx, probs in (("r0_f0", [0, 1], [0.9, 0.2]), ("r0_f1", [2, 3], [0.1, 0.8])):
        d = tmp_path / f
        d.mkdir()
        np.save(d / "test_idx.npy", np.array(idx))
        np.save(d / "M.npy", np.array(probs))
    t = error_table(df, X, tmp_path, models=("M",)).set_index("group")
    assert t.loc["all", "n_missed"] == 2 and t.loc["all", "n_false_pos"] == 1
    assert t.loc["own_https_no_brand", "share_missed"] == pytest.approx(0.5)
    assert t.loc["own_https_no_brand", "share_phishing"] == pytest.approx(2 / 3)
    assert t.loc["all", "share_false_pos"] == pytest.approx(1.0)


def test_tfidf_top_ngrams_sides() -> None:
    urls = ["login-pay.xyz", "pay-login.xyz", "news.org/blog", "blog.org/news"] * 5
    y = np.array([1, 1, 0, 0] * 5)
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 3))),
                     ("clf", LogisticRegression(random_state=0))]).fit(urls, y)
    t = tfidf_top_ngrams(pipe, k=3)
    assert set(t["side"]) == {"phishing", "benign"}
    assert (t.loc[t.side == "phishing", "coef"] > 0).all() and (t.loc[t.side == "benign", "coef"] < 0).all()


def test_paired_recall_gain_identical_models_zero() -> None:
    from src.analysis.paper2_explain import paired_recall_gain

    y = np.array([1, 1, 1, 0, 1, 1])
    p = np.array([True, False, True, True, True, False])
    r = paired_recall_gain(y, p, p, np.array(["a", "a", "b", "b", "c", "c"]), n_boot=50)
    assert r["diff"] == 0.0 and r["ci_low"] == 0.0 and r["ci_high"] == 0.0 and r["n_phishing"] == 5


def test_paired_recall_gain_positive() -> None:
    from src.analysis.paper2_explain import paired_recall_gain

    y = np.ones(6, dtype=int)
    a = np.ones(6, dtype=bool)
    b = np.array([True, False, True, False, True, False])
    r = paired_recall_gain(y, a, b, np.array(["a", "a", "b", "b", "c", "c"]), n_boot=200, seed=1)
    assert r["diff"] == pytest.approx(0.5) and 0.0 < r["ci_low"] <= 0.5 <= r["ci_high"]
