"""Generate a deterministic daily forecasting fixture in database row format."""

from datetime import date, timedelta
from random import Random


def generate(stores, items_per_store, selection_days, start=None, end=None, *, sales_days=420):
    if selection_days > sales_days:
        raise ValueError("Item selection requires more days than the fixture provides")
    rng = Random(12)
    first = date(2024, 1, 1)
    dates = [first + timedelta(days=i) for i in range(sales_days + 7)]
    series, selected, prices = [], {}, []
    for store in sorted(stores):
        state = store.split("_", 1)[0]
        if state not in {"CA", "TX", "WI"}:
            state = "CA"
        items = {
            item: [max(0, 2 * item + (day % 7 >= 5) + rng.randint(-2, 2)) for day in range(sales_days)]
            for item in range(4)
        }
        ranked = sorted(items, key=lambda item: (-sum(items[item][:selection_days]), item))
        for item in ranked[:items_per_store]:
            key = (store, f"SYNTH_{item:02d}")
            selected[key] = items[item]
            series.append((*key, state, "SYNTHETIC", "SYNTHETIC_1"))
            prices.extend((*key, week, 2 + item) for week in range(1, (len(dates) - 1) // 7 + 2))
    sales = [
        (*key, day.isoformat(), units[index])
        for index, day in enumerate(dates[:sales_days])
        if (start is None or day >= start) and (end is None or day <= end)
        for key, units in selected.items()
    ]
    if not sales:
        raise ValueError("The date range contains no observed sales dates")
    return {
        "series": series,
        "calendar": [
            (f"d_{index + 1}", day.isoformat(), index // 7 + 1, None, None, None, None, 0, 0, 0)
            for index, day in enumerate(dates)
        ],
        "prices": sorted(prices),
        "sales": sales,
        "quality": {"missing_price_days": 0, "positive_sales_without_price_days": 0},
    }
