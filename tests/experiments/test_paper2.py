from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import compute_metrics_ext, tpr_at_fpr
from src.experiments import paper2
from src.experiments.synthetic import write_corpus

MODELS = ["DecisionTree", "RandomForest", "LightGBM", "TFIDF_LR", "Voting", "Voting*", "Stacking", "Stacking*"]


def _cfg(tmp: Path) -> dict:
    corpus = write_corpus(tmp / "corpus.parquet", phish_per_month=15)
    cfg = paper2.load_config(None)
    cfg.update({"corpus": str(corpus), "manifest": None, "out_dir": str(tmp / "out"), "models": MODELS,
                "star_booster": "LightGBM", "n_jobs": 1})
    cfg["protocols"]["gkf"].update({"n_splits": 3, "repeats": 2})
    cfg["stats"]["bootstrap"]["n_boot"] = 50
    cfg["figures"]["models"] = ["TFIDF_LR", "Voting", "Voting*"]
    return cfg


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    tmp = tmp_path_factory.mktemp("paper2")
    cfg = _cfg(tmp)
    out = paper2.run(cfg, list(paper2.PROTOCOLS), use_mlflow=False)
    return cfg, out


def test_outputs(run_dir: tuple[dict, Path]) -> None:
    cfg, out = run_dir
    for f in ("meta.json", "tables.md", "gkf/per_split.csv", "gkf/stats_f1.csv", "temporal_fixed/bootstrap.csv",
              "temporal_expanding/per_split.csv", "fig_E2_f1_gkf.png", "fig_E3_recall_fixed.png"):
        assert (out / f).exists(), f
    gkf = pd.read_csv(out / "gkf/per_split.csv")
    assert len(gkf) == len(MODELS) * 3 * 2
    assert set(gkf["model"]) == set(MODELS)
    meta = json.loads((out / "meta.json").read_text())
    assert set(meta["protocols"]["gkf"]["fold_fingerprints"]) == {"r0", "r1"}
    fixed = pd.read_csv(out / "temporal_fixed/per_split.csv")
    assert set(fixed["test_month"]) == {"all", "2026-06", "2026-07", "2026-08", "2026-09"}
    st = pd.read_csv(out / "gkf/stats_f1.csv")
    assert len(st) == len(MODELS) - 1 and (st["model_a"] == "Voting*").all()


def test_folds_are_group_disjoint(run_dir: tuple[dict, Path]) -> None:
    _, out = run_dir
    folds = pd.read_parquet(out / "gkf/folds_r0.parquet")
    assert (folds.groupby("group")["fold"].nunique() == 1).all()


def test_resume_does_not_refit(run_dir: tuple[dict, Path]) -> None:
    cfg, out = run_dir
    f = out / "gkf/probs/r0_f0/RandomForest.npy"
    before = f.stat().st_mtime_ns
    per_before = pd.read_csv(out / "gkf/per_split.csv")
    paper2.run(cfg, ["gkf"], use_mlflow=False)
    assert f.stat().st_mtime_ns == before
    pd.testing.assert_frame_equal(per_before, pd.read_csv(out / "gkf/per_split.csv"))


def test_changed_corpus_is_rejected(run_dir: tuple[dict, Path], tmp_path: Path) -> None:
    cfg, _ = run_dir
    other = dict(cfg)
    other["corpus"] = str(write_corpus(tmp_path / "c2.parquet", phish_per_month=16))
    with pytest.raises(RuntimeError):
        paper2.run(other, ["gkf"], use_mlflow=False)


def test_config_validation(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("models: [NoSuchModel]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        paper2.load_config(bad)


def test_extra_metrics() -> None:
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.95])
    assert tpr_at_fpr(y, p, 0.0) == pytest.approx(0.5)
    m = compute_metrics_ext(y, p)
    assert {"pr_auc", "tpr_at_fpr_1pct"} <= set(m)


def test_sensitivity_outputs(run_dir: tuple[dict, Path]) -> None:
    cfg, out = run_dir
    info = json.loads((out / "sensitivity.json").read_text())
    assert info["mode"] == "subset_eval" and "pages.dev" in info["excluded_platforms"]
    assert info["excluded_rows"]["phishing"] > 0
    for protocol in paper2.PROTOCOLS:
        sens = pd.read_csv(out / protocol / "per_split_sensitivity.csv")
        assert set(sens["subset"]) <= {"no_deficit", "deficit_only"} and "no_deficit" in set(sens["subset"])
        assert (out / protocol / "summary_sensitivity.csv").exists()
        base = pd.read_csv(out / protocol / "per_split.csv")
        base = base if protocol == "temporal_expanding" else base[base["test_month"] == "all"]
        n_all = base.groupby("split_id")["n_test"].first()
        n_sub = sens[sens["model"] == MODELS[0]].groupby("split_id")["n_test"].sum()
        pd.testing.assert_series_equal(n_sub.sort_index(), n_all.sort_index(), check_names=False)
    tables = (out / "tables.md").read_text(encoding="utf-8")
    assert "Анализ чувствительности (вариант б)" in tables and "pages.dev" in tables
    assert (out / "gkf/stats_sensitivity_f1.csv").exists()


def test_sensitivity_metrics_match_cached_probs(run_dir: tuple[dict, Path]) -> None:
    cfg, out = run_dir
    df = paper2.load_corpus(Path(cfg["corpus"]))
    excluded, mask, _ = paper2.prepare_sensitivity(df, cfg)
    te = np.load(out / "gkf/probs/r0_f0/test_idx.npy")
    p = np.load(out / "gkf/probs/r0_f0/RandomForest.npy")
    sel = ~mask[te]
    want = compute_metrics_ext(df["label"].to_numpy()[te][sel], p[sel], threshold=0.5)
    sens = pd.read_csv(out / "gkf/per_split_sensitivity.csv")
    row = sens[(sens["split_id"] == "r0_f0") & (sens["model"] == "RandomForest") & (sens["subset"] == "no_deficit")]
    assert row["f1"].iloc[0] == pytest.approx(want["f1"]) and row["fpr"].iloc[0] == pytest.approx(want["fpr"])


def test_retrain_without_deficit_platforms(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg["models"] = ["DecisionTree", "TFIDF_LR"]
    cfg["stats"]["reference"] = "TFIDF_LR"
    cfg["figures"]["models"] = ["TFIDF_LR"]
    cfg["protocols"]["gkf"]["repeats"] = 1
    cfg["sensitivity"]["exclude_from_corpus"] = True
    out = paper2.run(cfg, ["gkf"], use_mlflow=False)
    info = json.loads((out / "sensitivity.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    full = pd.read_parquet(cfg["corpus"])
    assert info["mode"] == "retrained_without"
    assert meta["rows"] == len(full) - info["excluded_rows"]["phishing"] - info["excluded_rows"]["benign"]
    assert not (out / "gkf/per_split_sensitivity.csv").exists()
    assert "Прогон без платформ" in (out / "tables.md").read_text(encoding="utf-8")


def test_cli_exclude_flag_sets_separate_out_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict = {}

    def fake_run(cfg: dict, protocols: list[str], *, use_mlflow: bool = True) -> Path:
        seen.update(cfg)
        (tmp_path / "tables.md").write_text("x", encoding="utf-8")
        return tmp_path

    monkeypatch.setattr(paper2, "run", fake_run)
    assert paper2.main(["--config", "configs/paper2.yaml", "--exclude-deficit-platforms", "--no-mlflow"]) == 0
    assert seen["out_dir"] == "results/paper2_no_deficit" and seen["sensitivity"]["exclude_from_corpus"]


def test_interrupt_and_resume_equals_single_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.models import zoo

    def make(sub: str) -> dict:
        cfg = _cfg(tmp_path / sub)
        cfg["models"] = ["DecisionTree", "RandomForest", "TFIDF_LR", "Voting"]
        cfg["stats"]["reference"] = "Voting"
        cfg["figures"]["models"] = ["Voting"]
        cfg["protocols"]["gkf"]["repeats"] = 1
        return cfg

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    once = paper2.run(make("a"), ["gkf"], use_mlflow=False)
    cfg = make("b")
    real, calls = zoo.fit_predict, {"n": 0}

    def flaky(name, *a, **k):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt
        return real(name, *a, **k)

    monkeypatch.setattr(paper2, "fit_predict", flaky)
    with pytest.raises(KeyboardInterrupt):
        paper2.run(cfg, ["gkf"], use_mlflow=False)
    probs = Path(cfg["out_dir"]) / "gkf" / "probs"
    assert not list(probs.rglob(".*.tmp"))
    monkeypatch.setattr(paper2, "fit_predict", real)
    resumed = paper2.run(cfg, ["gkf"], use_mlflow=False)
    a = pd.read_csv(once / "gkf/per_split.csv")
    b = pd.read_csv(resumed / "gkf/per_split.csv")
    pd.testing.assert_frame_equal(a, b)


def test_save_npy_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "RandomForest.npy"
    paper2.save_npy(f, np.arange(5.0))

    def broken(fh, arr):  # type: ignore[no-untyped-def]
        fh.write(b"\x93NUMPY")
        raise KeyboardInterrupt

    monkeypatch.setattr(paper2.np, "save", broken)
    with pytest.raises(KeyboardInterrupt):
        paper2.save_npy(f, np.arange(9.0))
    monkeypatch.undo()
    assert np.array_equal(np.load(f), np.arange(5.0))
