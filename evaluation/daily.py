"""Chronological, forward-only evaluation for seven-day forecasts."""

import numpy as np
import pandas as pd

from features.daily import HORIZON, examples
from models.daily import BASELINE, BOOSTED, fit, prediction_rows


def split_origins(panel, calendar, scope, settings):
    validation, test = settings["validation_windows"], settings["test_windows"]
    step = pd.Timedelta(days=HORIZON)
    last = panel["date"].max()
    origins = [last - step * n for n in range(validation + test, 0, -1)]
    selection_day = calendar.loc[calendar["day_id"].eq(f"d_{scope['selection_days']}"), "date"].iloc[0]
    history_ready = panel["date"].min() + pd.Timedelta(days=settings["min_train_days"] - 1)
    if origins[0] < max(selection_day, history_ready):
        raise ValueError("Not enough history after item selection and training warmup for the requested windows.")
    return {"validation": origins[:validation], "test": origins[validation:]}


def backtest(panel, calendar, scope, evaluation_settings, model_settings, version):
    splits = split_origins(panel, calendar, scope, evaluation_settings)
    labeled = examples(panel, calendar, label_cutoff=panel["date"].max())
    results = []
    for split, origins in splits.items():
        for origin in origins:
            training = labeled.loc[labeled["date"].le(origin)]
            scoring = labeled.loc[labeled["origin"].eq(origin)]
            if len(scoring) != HORIZON * len(scope["series"]):
                raise ValueError(f"Incomplete backtest window at {origin.date()}.")
            model = fit(training, model_settings)
            fold_version = f"{version}-{origin:%Y%m%d}"
            results.append(prediction_rows(scoring, model, model_settings, scope["source"], fold_version)
                           .assign(split=split, train_through=origin))
    return pd.concat(results, ignore_index=True), labeled


def metrics(rows, keys):
    errors = rows["prediction"] - rows["actual"]
    stats = rows.assign(abs_error=errors.abs(), squared_error=errors.pow(2), signed_error=errors)
    result = stats.groupby(keys, sort=True).agg(
        observations=("actual", "size"), actual_units=("actual", "sum"),
        mae=("abs_error", "mean"), mse=("squared_error", "mean"),
        absolute_error=("abs_error", "sum"), bias_units=("signed_error", "mean"),
        signed_error=("signed_error", "sum"),
    ).reset_index()
    denominator = result["actual_units"].where(result["actual_units"].ne(0))
    result["rmse"] = np.sqrt(result.pop("mse"))
    result["wape_percent"] = 100 * result.pop("absolute_error") / denominator
    result["bias_percent"] = 100 * result.pop("signed_error") / denominator
    return result


def choose_policy(aggregate):
    validation = aggregate.loc[aggregate["split"].eq("validation")].set_index("model")
    score = "wape_percent" if validation["wape_percent"].notna().all() else "mae"
    return BOOSTED if validation.loc[BOOSTED, score] < validation.loc[BASELINE, score] else BASELINE
