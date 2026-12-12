from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.collector.models import utc_now_epoch
from src.collector.store import BENIGN_SOURCES, SCHEMA_VERSION, CollectorStore

TS = pa.timestamp("ms", tz="UTC")


def _ms(ts: int | None) -> int | None:
    return None if ts is None else ts * 1000


EXPORT_SCHEMA = pa.schema(
    [
        pa.field("source", pa.string(), nullable=False),
        pa.field("url_raw", pa.string(), nullable=False),
        pa.field("first_seen_ts", TS, nullable=False),
        pa.field("last_seen_ts", TS, nullable=False),
        pa.field("n_snapshots", pa.int32(), nullable=False),
        pa.field("first_seen_method", pa.string(), nullable=False),
        pa.field("source_ts", TS),
        pa.field("source_id", pa.string()),
        pa.field("target", pa.string()),
        pa.field("html_status", pa.string(), nullable=False),
    ]
)


def export_parquet(store: CollectorStore, out: Path, *, include_benign: bool = False) -> int:
    columns: dict[str, list[object]] = {f.name: [] for f in EXPORT_SCHEMA}
    for row in store.iter_urls():
        if not include_benign and row["source"] in BENIGN_SOURCES:
            continue
        columns["source"].append(row["source"])
        columns["url_raw"].append(row["url"])
        columns["first_seen_ts"].append(_ms(row["first_seen_at"]))
        columns["last_seen_ts"].append(_ms(row["last_seen_at"]))
        columns["n_snapshots"].append(row["n_snapshots"])
        columns["first_seen_method"].append(row["first_seen_method"])
        columns["source_ts"].append(_ms(row["source_ts"]))
        columns["source_id"].append(row["source_id"])
        columns["target"].append(row["target"])
        columns["html_status"].append(row["html_status"])
    arrays = [pa.array(columns[f.name], type=f.type) for f in EXPORT_SCHEMA]
    table = pa.Table.from_arrays(arrays, schema=EXPORT_SCHEMA).replace_schema_metadata(
        {"collector_schema_version": str(SCHEMA_VERSION), "exported_at": str(utc_now_epoch())}
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    return table.num_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export collector URLs to Parquet.")
    parser.add_argument("--db", type=Path, default=Path("data/collector/collector.sqlite"))
    parser.add_argument("--out", type=Path, default=Path("data/interim/feed_observations.parquet"))
    parser.add_argument("--include-benign", action="store_true",
                        help="выгрузить и benign-URL очереди живого HTML (H1); не для build_corpus")
    args = parser.parse_args(argv)
    with CollectorStore(args.db) as store:
        n = export_parquet(store, args.out, include_benign=args.include_benign)
    print(f"exported {n} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
