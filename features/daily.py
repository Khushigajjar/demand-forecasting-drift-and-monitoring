"""Build direct forecast features from an explicit end-of-day origin."""

import json

import pandas as pd

from ingestion.store import connect


HORIZON = 7
KEYS = ["store_id", "item_id"]
LAGS = (1, 7, 14, 28)
CATEGORICAL = [
    *KEYS, "state_id", "cat_id", "dept_id", "event_name_1", "event_type_1",
    "event_name_2", "event_type_2",
]
FEATURES = [
    *CATEGORICAL, "horizon", *(f"lag_{lag}" for lag in LAGS),
    "mean_7", "std_7", "mean_28", "std_28", "nonzero_28",
    "day_of_week", "month", "iso_week", "snap", "origin_price", "price_vs_prior_28",
]


def load_inputs(path, database_url=None):
    if not database_url and not path.is_file():
        raise ValueError(f"No ingestion database at {path}. Run python -m ingestion first.")
    with connect(path, database_url) as (connection, _):
        cursor = connection.cursor()
        cursor.execute("BEGIN" if database_url is None else "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        cursor.execute("SELECT scope FROM dataset_scope WHERE id = 1")
        scope = cursor.fetchone()
        if scope is None:
            raise ValueError("No successful ingestion batch in this database.")
        scope = json.loads(scope[0])
        frames = {}
        for table in ("series", "sales", "calendar", "prices"):
            cursor.execute(f"SELECT * FROM {table}")
            frames[table] = pd.DataFrame.from_records(
                cursor.fetchall(), columns=[column[0] for column in cursor.description],
            )
    return scope, frames


def build_origins(frames):
    sales = frames["sales"].copy()
    calendar = frames["calendar"].copy()
    for table in (sales, calendar):
        table["date"] = pd.to_datetime(table["date"])
    if sales.empty:
        raise ValueError("No observed sales. Run ingestion first.")
    bounds = sales.groupby(KEYS)["date"].agg(["min", "max", "size"])
    if (
        len(bounds) != len(frames["series"])
        or bounds["min"].nunique() != 1
        or bounds["max"].nunique() != 1
        or not bounds["size"].eq((bounds["max"] - bounds["min"]).dt.days + 1).all()
    ):
        raise ValueError("Sales must cover the same contiguous dates for every selected series.")
    panel = (
        sales.merge(frames["series"], on=KEYS, validate="many_to_one")
        .merge(calendar[["date", "retail_week"]], on="date", how="left", validate="many_to_one")
        .merge(frames["prices"], on=[*KEYS, "retail_week"], how="left", validate="many_to_one")
        .sort_values([*KEYS, "date"])
        .reset_index(drop=True)
    )
    if panel["retail_week"].isna().any():
        raise ValueError("Calendar is missing an observed sales date.")
    units = panel.groupby(KEYS, sort=False)["units"]
    for lag in LAGS:
        panel[f"lag_{lag}"] = units.shift(lag - 1)
    for window in (7, 28):
        panel[f"mean_{window}"] = units.transform(lambda values: values.rolling(window).mean())
        panel[f"std_{window}"] = units.transform(lambda values: values.rolling(window).std(ddof=0))
    panel["nonzero_28"] = units.transform(lambda values: values.gt(0).rolling(28).sum())
    panel["origin_price"] = panel["sell_price"]
    prior_price = panel.groupby(KEYS, sort=False)["sell_price"].transform(
        lambda values: values.shift(1).rolling(28, min_periods=7).mean()
    )
    panel["price_vs_prior_28"] = panel["origin_price"] / prior_price - 1
    return panel, calendar


def examples(panel, calendar, first_origin=None, last_origin=None, label_cutoff=None):
    """Generate horizon-specific rows. Only a training/evaluation caller can attach labels."""
    origins = panel.loc[panel["lag_28"].notna()]
    if first_origin is not None:
        origins = origins.loc[origins["date"].ge(first_origin)]
    if last_origin is not None:
        origins = origins.loc[origins["date"].le(last_origin)]
    if origins.empty:
        raise ValueError("No eligible origins with at least 28 observed days.")
    origins = origins.drop(columns=["retail_week", "sell_price", "units"]).rename(columns={"date": "origin"})
    history = panel[[*KEYS, "date", "units"]]
    result = []
    for horizon in range(1, HORIZON + 1):
        rows = origins.assign(horizon=horizon, date=origins["origin"] + pd.Timedelta(days=horizon))
        if label_cutoff is not None:
            rows = rows.loc[rows["date"].le(label_cutoff)]
        rows = rows.merge(calendar.drop(columns=["retail_week", "day_id"]), on="date", how="left",
                          validate="many_to_one", indicator=True)
        if not rows["_merge"].eq("both").all():
            raise ValueError("Calendar does not cover every requested forecast date.")
        rows = rows.drop(columns="_merge")
        rows["day_of_week"] = rows["date"].dt.dayofweek
        rows["month"] = rows["date"].dt.month
        rows["iso_week"] = rows["date"].dt.isocalendar().week.astype(int)
        rows["snap"] = rows["snap_ca"].where(rows["state_id"].eq("CA"), rows["snap_tx"].where(
            rows["state_id"].eq("TX"), rows["snap_wi"],
        ))
        rows = rows.drop(columns=["snap_ca", "snap_tx", "snap_wi"])
        rows["seasonal_naive"] = seasonal_value(rows, history)
        if label_cutoff is not None:
            rows = rows.merge(history.rename(columns={"units": "actual"}), on=[*KEYS, "date"],
                              validate="many_to_one")
        result.append(rows)
    return pd.concat(result, ignore_index=True)


def seasonal_value(rows, history):
    lookup = rows[KEYS].assign(date=rows["date"] - pd.Timedelta(days=7))
    return lookup.merge(history, on=[*KEYS, "date"], how="left", validate="many_to_one")["units"].to_numpy()


def model_matrix(rows):
    matrix = rows[FEATURES].copy()
    for column in CATEGORICAL:
        matrix[column] = matrix[column].astype("category")
    return matrix
