"""Transactional storage for PostgreSQL and local SQLite."""

import json
import sqlite3
from contextlib import contextmanager


TABLES = {
    "series": (
        "store_id TEXT, item_id TEXT, state_id TEXT NOT NULL, cat_id TEXT NOT NULL, dept_id TEXT NOT NULL",
        ("store_id", "item_id", "state_id", "cat_id", "dept_id"), 2,
    ),
    "calendar": (
        "day_id TEXT, date TEXT NOT NULL UNIQUE, retail_week INTEGER NOT NULL, "
        "event_name_1 TEXT, event_type_1 TEXT, event_name_2 TEXT, event_type_2 TEXT, "
        "snap_ca INTEGER NOT NULL, snap_tx INTEGER NOT NULL, snap_wi INTEGER NOT NULL",
        ("day_id", "date", "retail_week", "event_name_1", "event_type_1", "event_name_2",
         "event_type_2", "snap_ca", "snap_tx", "snap_wi"), 1,
    ),
    "prices": (
        "store_id TEXT, item_id TEXT, retail_week INTEGER, sell_price DOUBLE PRECISION NOT NULL",
        ("store_id", "item_id", "retail_week", "sell_price"), 3,
    ),
    "sales": (
        "store_id TEXT, item_id TEXT, date TEXT, units INTEGER NOT NULL CHECK (units >= 0)",
        ("store_id", "item_id", "date", "units"), 3,
    ),
}


@contextmanager
def connect(local_path, database_url):
    if database_url:
        import psycopg

        with psycopg.connect(database_url) as connection:
            yield connection, "%s"
    else:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(local_path, timeout=30)
        try:
            with connection:
                yield connection, "?"
        finally:
            connection.close()


def initialize(cursor):
    for name, (definition, columns, key_count) in TABLES.items():
        keys = ", ".join(columns[:key_count])
        cursor.execute(f"CREATE TABLE IF NOT EXISTS {name} ({definition}, PRIMARY KEY ({keys}))")
    cursor.execute(
        "CREATE TABLE IF NOT EXISTS ingestion_runs ("
        "run_id TEXT PRIMARY KEY, source TEXT NOT NULL, started_at TEXT NOT NULL, "
        "finished_at TEXT NOT NULL, status TEXT NOT NULL, report TEXT NOT NULL)"
    )
    cursor.execute("CREATE TABLE IF NOT EXISTS dataset_scope (id INTEGER PRIMARY KEY, scope TEXT NOT NULL)")


def record(cursor, placeholder, report):
    args = ", ".join([placeholder] * 6)
    cursor.execute(
        f"INSERT INTO ingestion_runs VALUES ({args})",
        (
            report["run_id"], report["source"], report["started_at"], report["finished_at"],
            report["status"], json.dumps(report, sort_keys=True),
        ),
    )


def write_batch(cursor, placeholder, batch, scope):
    serialized = json.dumps(scope, sort_keys=True)
    cursor.execute(
        f"INSERT INTO dataset_scope VALUES (1, {placeholder}) ON CONFLICT (id) DO NOTHING",
        (serialized,),
    )
    cursor.execute("SELECT scope FROM dataset_scope WHERE id = 1")
    if cursor.fetchone()[0] != serialized:
        raise ValueError("Database scope differs from this batch. Use a separate database.")
    for name, (_, columns, key_count) in TABLES.items():
        rows = batch[name]
        if not rows:
            continue
        fields = ", ".join(columns)
        keys = ", ".join(columns[:key_count])
        updates = ", ".join(f"{column} = excluded.{column}" for column in columns[key_count:])
        args = ", ".join([placeholder] * len(columns))
        cursor.executemany(
            f"INSERT INTO {name} ({fields}) VALUES ({args}) "
            f"ON CONFLICT ({keys}) DO UPDATE SET {updates}",
            rows,
        )
