from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from src.data.fetch_tranco import ListNotPublishedError, fetch, main, set_list_id, write_list

CFG = """inputs:
  feed_observations: x.parquet
  tranco: {path}   # rank,domain
  tranco_list_id: "FILL_ME"   # постоянный ID
other: 1
"""


class _List:
    list_id = "ABC12"

    def top(self, n: int) -> list[str]:
        return ["google.com", "Example.ORG", "kaspi.kz"][:n]


class _Client:
    def list(self, date: str) -> _List:  # noqa: A002 — имя как в пакете tranco
        assert date == "2026-09-30"
        return _List()


def test_set_list_id_keeps_comment_and_guards() -> None:
    out = set_list_id(CFG.format(path="t.csv"), "ABC12")
    assert 'tranco_list_id: "ABC12"   # постоянный ID' in out
    assert set_list_id(out, "ABC12") == out
    with pytest.raises(ValueError):
        set_list_id(out, "ZZZ")
    with pytest.raises(ValueError):
        set_list_id("inputs: {}\n", "ABC12")


def test_write_list(tmp_path: Path) -> None:
    write_list(["A.com", "b.org"], tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text() == "1,a.com\n2,b.org\n"


def test_fetch_updates_all_configs(tmp_path: Path) -> None:
    lst = tmp_path / "tranco.csv"
    c1, c2 = tmp_path / "a.yaml", tmp_path / "b.yaml"
    for c in (c1, c2):
        c.write_text(CFG.format(path=lst.as_posix()), encoding="utf-8")
    meta = fetch(date(2026, 9, 30), [c1, c2], client_factory=lambda _: _Client())
    assert meta["list_id"] == "ABC12" and meta["n_domains"] == 3
    assert lst.read_text().splitlines()[1] == "2,example.org"
    assert all('"ABC12"' in c.read_text(encoding="utf-8") for c in (c1, c2))
    assert json.loads((tmp_path / "tranco_meta.json").read_text())["sha256"] == meta["sha256"]


class _UnpublishedClient:
    def list(self, date: str) -> _List:  # noqa: A002
        raise AttributeError("The daily list for this date is currently unavailable.")


def test_unpublished_list_leaves_configs_untouched(tmp_path: Path) -> None:
    lst = tmp_path / "tranco.csv"
    c1 = tmp_path / "a.yaml"
    c1.write_text(CFG.format(path=lst.as_posix()), encoding="utf-8")
    before = c1.read_text(encoding="utf-8")
    with pytest.raises(ListNotPublishedError, match="ещё не опубликован"):
        fetch(date(2026, 9, 30), [c1], client_factory=lambda _: _UnpublishedClient())
    assert c1.read_text(encoding="utf-8") == before and not lst.exists()


def test_main_reports_missing_config_without_traceback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c1 = tmp_path / "a.yaml"
    c1.write_text(CFG.format(path=(tmp_path / "t.csv").as_posix()).replace('"FILL_ME"', '"OLD01"'),
                  encoding="utf-8")
    assert main(["--config", str(c1), "--date", "2026-09-28"]) == 2
    assert "OLD01" in capsys.readouterr().err


def test_main_reports_missing_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--config", str(tmp_path / "nope.yaml")]) == 2
    assert "корня проекта" in capsys.readouterr().err


def test_fetch_list_only_does_not_touch_configs(tmp_path: Path) -> None:
    from src.data.fetch_tranco import fetch_list_only

    out = tmp_path / "tranco_2026-09-30.csv"
    meta = fetch_list_only(date(2026, 9, 30), out, client_factory=lambda _: _Client())
    assert out.read_text().splitlines() == ["1,google.com", "2,example.org", "3,kaspi.kz"]
    side = json.loads((tmp_path / "tranco_2026-09-30.csv.meta.json").read_text())
    assert side == meta and meta["list_id"] == "ABC12" and len(meta["sha256"]) == 64
    with pytest.raises(FileExistsError):
        fetch_list_only(date(2026, 9, 30), out, client_factory=lambda _: _Client())
