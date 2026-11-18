"""Generate a small deterministic M5-shaped fixture for development."""

import csv
from datetime import date, timedelta
from random import Random

from ingestion.m5 import CALENDAR_FILE, EVENT_COLUMNS, PRICES_FILE, SALES_FILE, SERIES_COLUMNS, SNAP_COLUMNS


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)


def generate(folder, stores, sales_days=420):
    rng = Random(12)
    first = date(2024, 1, 1)
    dates = [first + timedelta(days=i) for i in range(sales_days + 7)]
    series = [(store, f"SYNTH_{item:02d}") for store in stores for item in range(4)]
    write_csv(folder / CALENDAR_FILE, ("d", "date", "wm_yr_wk", *EVENT_COLUMNS, *SNAP_COLUMNS), (
        (f"d_{i + 1}", day, i // 7 + 1, "", "", "", "", 0, 0, 0)
        for i, day in enumerate(dates)
    ))
    write_csv(folder / SALES_FILE, (*SERIES_COLUMNS, *(f"d_{i + 1}" for i in range(sales_days))), (
        (store, item, state if state in {"CA", "TX", "WI"} else "CA", "SYNTHETIC", "SYNTHETIC_1",
         *(max(0, 2 * (index % 4) + (day % 7 >= 5) + rng.randint(-2, 2)) for day in range(sales_days)))
        for index, (store, item) in enumerate(series)
        for state in [store.split("_", 1)[0]]
    ))
    write_csv(folder / PRICES_FILE, ("store_id", "item_id", "wm_yr_wk", "sell_price"), (
        (store, item, week, 2 + index % 4)
        for index, (store, item) in enumerate(series)
        for week in range(1, (len(dates) - 1) // 7 + 2)
    ))
