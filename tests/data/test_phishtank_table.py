from __future__ import annotations

import bz2
import json
from pathlib import Path

from src.data.phishtank_table import COLUMNS, dump_to_frame, main

DUMP = [
    {"phish_id": 2, "url": "http://b.example/login", "submission_time": "2026-09-30T10:00:00+00:00",
     "verification_time": "2026-10-01T11:00:00+00:00", "target": "Other", "verified": "yes", "online": "yes"},
    {"phish_id": 1, "url": "https://a.example/", "submission_time": "2026-08-01T00:00:00+00:00",
     "verification_time": "2026-08-01T01:00:00+00:00", "target": "PayPal"},
    {"phish_id": 3, "url": "https://a.example/", "submission_time": "2026-08-02T00:00:00+00:00"},
    {"phish_id": 4, "url": "ftp://c.example/x"},
]


def test_dump_to_frame_columns_order_and_dedup() -> None:
    df = dump_to_frame(bz2.compress(json.dumps(DUMP).encode()))
    assert tuple(df.columns) == COLUMNS
    assert df["url_raw"].tolist() == ["http://b.example/login", "https://a.example/"]
    assert df["phish_id"].tolist() == ["2", "1"]
    assert str(df["submission_time"].iloc[0]) == "2026-09-30 10:00:00+00:00"
    assert str(df["verification_time"].dtype) == "datetime64[ms, UTC]"


def test_main_writes_table_and_meta(tmp_path: Path) -> None:
    dump = tmp_path / "20261002T000809Z_abcd1234.json.bz2"
    dump.write_bytes(bz2.compress(json.dumps(DUMP).encode()))
    out = tmp_path / "pt" / "phishtank.parquet"
    assert main(["--dump", str(dump), "--out", str(out)]) == 0
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["rows"] == 2 and meta["size_mb"] < 100 and len(meta["dump_sha256"]) == 64
