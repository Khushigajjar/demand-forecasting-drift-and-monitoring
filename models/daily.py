"""Train and serve the two seven-day forecasting policies."""

import numpy as np
import pandas as pd

from features.daily import FEATURES, model_matrix


BASELINE = "seasonal_naive"
BOOSTED = "lightgbm"


def fit(rows, settings):
    import lightgbm as lgb

    if rows.empty:
        raise ValueError("Training cutoff leaves no labeled examples.")
    dataset = lgb.Dataset(model_matrix(rows), label=rows["actual"])
    return lgb.train({
        "objective": "regression_l1", "verbosity": -1, "deterministic": True,
        "force_col_wise": True, "num_threads": 2, "seed": settings["seed"],
        "num_leaves": settings["num_leaves"], "learning_rate": settings["learning_rate"],
    }, dataset, num_boost_round=settings["rounds"])


def predict(rows, booster, settings):
    if booster.feature_name() != FEATURES:
        raise ValueError("Model feature schema does not match the forecasting code.")
    sparse = rows["nonzero_28"].le(settings["sparse_nonzero_days"])
    boosted = rows["mean_28"].to_numpy(dtype=float, copy=True)
    if not sparse.all():
        boosted[~sparse.to_numpy()] = booster.predict(model_matrix(rows.loc[~sparse]), num_threads=2)
    return {
        BASELINE: (rows["seasonal_naive"].to_numpy(), np.full(len(rows), BASELINE, dtype=object)),
        BOOSTED: (np.maximum(boosted, 0), np.where(sparse, "sparse_mean_28", BOOSTED)),
    }


def prediction_rows(rows, booster, settings, source, version):
    keys = ["origin", "date", "store_id", "item_id", "horizon"]
    if "actual" in rows:
        keys.append("actual")
    return pd.concat([
        rows[keys].assign(
            source=source, model=model, model_version=version, method=method, prediction=values,
        )
        for model, (values, method) in predict(rows, booster, settings).items()
    ], ignore_index=True).sort_values(["origin", "model", "store_id", "item_id", "horizon"])
