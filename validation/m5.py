"""Checks shared by the M5 ingestion readers."""

from datetime import date
from decimal import Decimal, InvalidOperation


def require_columns(actual, required, filename):
    columns = actual or []
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(f"{filename}: missing columns {', '.join(sorted(missing))}")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{filename}: duplicate column names")


def unique_add(records, key, value, filename):
    if key in records:
        raise ValueError(f"{filename}: duplicate key {key!r}")
    records[key] = value


def identifier(value):
    if not value or not value.strip():
        raise ValueError("missing identifier")
    return value.strip()


def iso_date(value):
    return date.fromisoformat(identifier(value))


def integer(value, minimum=0):
    result = int(identifier(value))
    if result < minimum:
        raise ValueError(f"expected integer >= {minimum}, got {value!r}")
    return result


def price(value):
    try:
        result = Decimal(identifier(value))
    except InvalidOperation as exc:
        raise ValueError(f"invalid sell price {value!r}") from exc
    if not result.is_finite() or result <= 0:
        raise ValueError(f"expected finite positive sell price, got {value!r}")
    result = float(result)
    if not 0 < result < float("inf"):
        raise ValueError(f"sell price outside supported range: {value!r}")
    return result
