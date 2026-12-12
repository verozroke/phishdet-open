from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from src.collector.sources import parse_phishtank_json

COLUMNS: tuple[str, ...] = ("url_raw", "phish_id", "submission_time", "verification_time", "target")
GITHUB_LIMIT_MB = 100.0


def dump_to_frame(content: bytes) -> pd.DataFrame:
    recs = parse_phishtank_json(content)
    df = pd.DataFrame({
        "url_raw": [r.url for r in recs],
        "phish_id": [r.source_id for r in recs],
        "submission_time": pd.to_datetime([r.source_ts for r in recs], unit="s", utc=True),
        "verification_time": pd.to_datetime([r.fresh_ts for r in recs], unit="s", utc=True),
        "target": [r.target for r in recs],
    }, columns=list(COLUMNS))
    for c in ("submission_time", "verification_time"):
        df[c] = df[c].astype("datetime64[ms, UTC]")
    return df.sort_values("url_raw", kind="mergesort").reset_index(drop=True)


def union_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        raise ValueError("no dumps given")
    df = pd.concat([f.assign(_order=i) for i, f in enumerate(frames)], ignore_index=True)
    df = df.sort_values(["url_raw", "_order"], kind="mergesort")
    df = df[~df.duplicated("url_raw", keep="first")]
    return df[list(COLUMNS)].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PhishTank raw dump -> Parquet table (url, times).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dump", type=Path, help="сырой дамп .json.bz2 (rsync с сервера)")
    src.add_argument("--dumps", type=Path, nargs="+", help="несколько дампов: объединение без повторов адреса")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.dumps:
        return _write_union(sorted(args.dumps, key=lambda p: p.name), args.out)
    content = args.dump.read_bytes()
    df = dump_to_frame(content)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    size_mb = args.out.stat().st_size / 2**20
    meta = {"dump": args.dump.name, "dump_sha256": hashlib.sha256(content).hexdigest(), "rows": int(len(df)),
            "submission_min": str(df["submission_time"].min()), "submission_max": str(df["submission_time"].max()),
            "verification_max": str(df["verification_time"].max()), "file": str(args.out),
            "size_mb": round(size_mb, 2), "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    if size_mb >= GITHUB_LIMIT_MB:
        print(f"ошибка: {size_mb:.1f} МБ — больше лимита GitHub {GITHUB_LIMIT_MB:.0f} МБ; файл не коммитить",
              file=sys.stderr)
        return 1
    return 0


def _write_union(dumps: list[Path], out: Path) -> int:
    frames, listed = [], []
    for p in dumps:
        content = p.read_bytes()
        f = dump_to_frame(content)
        frames.append(f)
        listed.append({"dump": p.name, "dump_sha256": hashlib.sha256(content).hexdigest(), "rows": int(len(f))})
    df = union_frames(frames)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    size_mb = out.stat().st_size / 2**20
    meta = {"dumps": listed, "n_dumps": len(listed), "rows": int(len(df)),
            "submission_min": str(df["submission_time"].min()), "submission_max": str(df["submission_time"].max()),
            "verification_max": str(df["verification_time"].max()), "file": str(out),
            "size_mb": round(size_mb, 2), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "dumps"}, indent=2))
    if size_mb >= GITHUB_LIMIT_MB:
        print(f"ошибка: {size_mb:.1f} МБ — больше лимита GitHub {GITHUB_LIMIT_MB:.0f} МБ; файл не коммитить",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
