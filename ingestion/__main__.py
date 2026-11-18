"""Load a date-bounded M5 batch or an explicitly labeled development fixture."""

import argparse
import json
import os
import sys
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ingestion.m5 import load_batch
from ingestion.store import TABLES, connect, initialize, record, write_batch
from ingestion.synthetic import generate


def now():
    return datetime.now(UTC).isoformat()


def ingest(args, scope, url):
    report = {
        "run_id": str(uuid4()), "source": args.source, "started_at": now(),
        "requested_start": str(args.start) if args.start else None,
        "requested_end": str(args.end) if args.end else None,
    }
    try:
        if args.source == "synthetic":
            with TemporaryDirectory() as temporary:
                folder = Path(temporary)
                generate(folder, scope["stores"], max(420, scope["selection_days"]))
                batch = load_batch(folder, **scope, start=args.start, end=args.end)
        else:
            batch = load_batch(args.input, **scope, start=args.start, end=args.end)
        with connect(args.local_db, url) as (connection, placeholder):
            cursor = connection.cursor()
            initialize(cursor)
            write_batch(cursor, placeholder, batch, {
                "source": args.source, **scope, "series": [list(row[:2]) for row in batch["series"]],
            })
            report.update(
                status="succeeded", finished_at=now(), quality=batch["quality"],
                batch_rows={name: len(batch[name]) for name in TABLES},
            )
            record(cursor, placeholder, report)
    except Exception as exc:
        report.update(status="failed", finished_at=now(), error=str(exc))
        try:
            with connect(args.local_db, url) as (connection, placeholder):
                cursor = connection.cursor()
                initialize(cursor)
                record(cursor, placeholder, report)
        except Exception as audit_error:
            print(f"Could not persist ingestion audit: {audit_error}", file=sys.stderr)
        print(json.dumps(report, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("m5", "synthetic"), default="m5")
    parser.add_argument("--input", type=Path, default=Path("data/raw/m5"))
    parser.add_argument("--config", type=Path, default=Path("configs/m5.toml"))
    parser.add_argument("--local-db", type=Path)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    args = parser.parse_args()
    if args.start and args.end and args.start > args.end:
        parser.error("--start must be on or before --end")
    url = None if args.local_db else os.environ.get("DATABASE_URL")
    args.local_db = args.local_db or Path(f"data/local/{args.source}.sqlite")
    try:
        with args.config.open("rb") as config:
            scope = tomllib.load(config)["scope"]
        stores = scope["stores"]
        if not isinstance(stores, list) or not stores or not all(isinstance(s, str) and s.strip() for s in stores):
            raise ValueError("stores must be a nonempty list of store IDs")
        scope["stores"] = sorted(set(stores))
        for key in ("items_per_store", "selection_days"):
            if type(scope[key]) is not int or scope[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"invalid config: {exc}")
    return ingest(args, scope, url)


if __name__ == "__main__":
    sys.exit(main())
