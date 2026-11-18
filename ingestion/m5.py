"""Read a deterministic subset of the Walmart M5 competition CSVs."""

import csv
import re
from collections import Counter, defaultdict
from datetime import timedelta

from validation.m5 import identifier, integer, iso_date, price, require_columns, unique_add


SALES_FILE = "sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv"
SERIES_COLUMNS = ("store_id", "item_id", "state_id", "cat_id", "dept_id")
EVENT_COLUMNS = ("event_name_1", "event_type_1", "event_name_2", "event_type_2")
SNAP_COLUMNS = ("snap_CA", "snap_TX", "snap_WI")
DAY_PATTERN = re.compile(r"d_([1-9][0-9]*)")


def read_csv(folder, filename, required):
    with (folder / filename).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        require_columns(reader.fieldnames, required, filename)
        yield reader.fieldnames
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{filename}:{reader.line_num}: wrong number of fields")
            yield row


def day_number(value):
    match = DAY_PATTERN.fullmatch(identifier(value))
    if match is None:
        raise ValueError(f"invalid M5 day identifier {value!r}")
    return int(match[1])


def load_calendar(folder):
    rows = read_csv(folder, CALENDAR_FILE, ("d", "date", "wm_yr_wk", *EVENT_COLUMNS, *SNAP_COLUMNS))
    next(rows)
    result, dates = {}, set()
    for row in rows:
        day, date = day_number(row["d"]), iso_date(row["date"])
        if date in dates:
            raise ValueError(f"{CALENDAR_FILE}: duplicate date {date}")
        dates.add(date)
        snap = tuple(integer(row[column]) for column in SNAP_COLUMNS)
        if any(flag > 1 for flag in snap):
            raise ValueError(f"{CALENDAR_FILE}: SNAP flags must be 0 or 1")
        unique_add(result, day, (
            date, integer(row["wm_yr_wk"], 1),
            *(row[column].strip() or None for column in EVENT_COLUMNS), *snap,
        ), CALENDAR_FILE)
    if not result or sorted(result) != list(range(1, len(result) + 1)):
        raise ValueError(f"{CALENDAR_FILE}: expected contiguous day IDs starting at d_1")
    if any(result[day][0] != result[1][0] + timedelta(days=day - 1) for day in result):
        raise ValueError(f"{CALENDAR_FILE}: dates must be contiguous and match day IDs")
    return result


def select_series(folder, stores, limit, selection_days):
    rows = read_csv(folder, SALES_FILE, SERIES_COLUMNS)
    fields = next(rows)
    days = sorted(day_number(field) for field in fields if field.startswith("d_"))
    if days != list(range(1, len(days) + 1)) or len(days) < selection_days:
        raise ValueError(f"{SALES_FILE}: expected contiguous day columns and {selection_days} selection days")
    sales_by_series, rankings = {}, defaultdict(list)
    for row in rows:
        store = identifier(row["store_id"])
        if store not in stores:
            continue
        item = identifier(row["item_id"])
        metadata = tuple(identifier(row[column]) for column in SERIES_COLUMNS[2:])
        if f"snap_{metadata[0]}" not in SNAP_COLUMNS:
            raise ValueError(f"{SALES_FILE}: unsupported state {metadata[0]!r}")
        sales = tuple(integer(row[f"d_{day}"]) for day in days)
        unique_add(sales_by_series, (store, item), (metadata, sales), SALES_FILE)
        rankings[store].append((-sum(sales[:selection_days]), item))
    missing = set(stores) - rankings.keys()
    if missing:
        raise ValueError(f"{SALES_FILE}: no sales series for {', '.join(sorted(missing))}")
    selected = {
        (store, item): sales_by_series[store, item]
        for store in sorted(stores)
        for _, item in sorted(rankings[store])[:limit]
    }
    return selected, days


def load_prices(folder, selected, calendar):
    rows = read_csv(folder, PRICES_FILE, ("store_id", "item_id", "wm_yr_wk", "sell_price"))
    next(rows)
    calendar_weeks = {record[1] for record in calendar.values()}
    prices = {}
    for row in rows:
        series = (identifier(row["store_id"]), identifier(row["item_id"]))
        if series in selected:
            week = integer(row["wm_yr_wk"], 1)
            if week not in calendar_weeks:
                raise ValueError(f"{PRICES_FILE}: retail week {week} missing from calendar")
            unique_add(prices, (*series, week), price(row["sell_price"]), PRICES_FILE)
    return prices


def load_batch(folder, stores, items_per_store, selection_days, start=None, end=None):
    calendar = load_calendar(folder)
    selected, days = select_series(folder, stores, items_per_store, selection_days)
    if days[-1] not in calendar:
        raise ValueError(f"{SALES_FILE}: sales days extend beyond the calendar")
    prices = load_prices(folder, selected, calendar)
    quality = Counter(missing_price_days=0, positive_sales_without_price_days=0)
    sales = []
    for day in days:
        date, week, *_ = calendar[day]
        if (start and date < start) or (end and date > end):
            continue
        for (store, item), (_, units) in selected.items():
            quantity = units[day - 1]
            sales.append((store, item, date.isoformat(), quantity))
            if (store, item, week) not in prices:
                quality["missing_price_days"] += 1
                quality["positive_sales_without_price_days"] += quantity > 0
    if not sales:
        raise ValueError("The date range contains no observed sales dates")
    return {
        "series": [(*key, *metadata) for key, (metadata, _) in selected.items()],
        "calendar": [(f"d_{day}", record[0].isoformat(), *record[1:]) for day, record in sorted(calendar.items())],
        "prices": [(*key, value) for key, value in sorted(prices.items())],
        "sales": sales,
        "quality": dict(quality),
    }
