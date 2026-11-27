"""Feature drift and realized forecast performance are separate signals."""

from datetime import UTC, datetime

import pandas as pd

from evaluation.daily import metrics
from features.daily import HORIZON, KEYS


DRIFT_FEATURES = ["origin_price", "price_vs_prior_28", "lag_1", "lag_7", "mean_7", "mean_28"]


def window(panel, through, days):
    return panel.loc[
        panel["date"].between(through - pd.Timedelta(days=days - 1), through)
        & panel["lag_28"].notna(), ["date", *KEYS, *DRIFT_FEATURES],
    ].sort_values(["date", *KEYS])


def drift_report(reference, current, config, output):
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    checked = [
        feature for feature in DRIFT_FEATURES
        if min(reference[feature].count(), current[feature].count()) >= config["min_samples"]
    ]
    rows = {
        feature: {
            "feature": feature, "reference_count": int(reference[feature].count()),
            "current_count": int(current[feature].count()), "p_value": None,
            "threshold": config["ks_threshold"], "status": "insufficient_data",
        }
        for feature in DRIFT_FEATURES
    }
    if checked:
        definition = DataDefinition(numerical_columns=checked)
        snapshot = Report([
            ValueDrift(column=name, method="ks", threshold=config["ks_threshold"]) for name in checked
        ]).run(
            Dataset.from_pandas(current[checked], data_definition=definition),
            Dataset.from_pandas(reference[checked], data_definition=definition),
        )
        snapshot.save_html(str(output / "evidently.html"))
        for feature, metric in zip(checked, snapshot.dict()["metrics"], strict=True):
            value = float(metric["value"])
            rows[feature].update(
                p_value=value, status="drift" if value <= config["ks_threshold"] else "stable",
            )
    return pd.DataFrame(rows.values())


def performance_report(forecasts, panel, scope, manifest, as_of, config, reference_wape):
    columns = [*KEYS, "origin", "date", "horizon", "source", "model", "model_version", "prediction"]
    forecasts = forecasts[columns].copy()
    forecasts = forecasts.loc[forecasts["origin"].le(as_of)]
    if forecasts.empty:
        raise ValueError("No forecast origins at or before the monitoring date.")
    if not forecasts["source"].eq(scope["source"]).all():
        raise ValueError("Forecast source does not match the data source.")
    forecasts = forecasts.loc[
        forecasts["model"].eq(manifest["recommendation_from_validation"])
        & forecasts["model_version"].eq(manifest["version"])
    ].drop_duplicates()
    if forecasts.empty or forecasts.duplicated([*KEYS, "origin", "date"]).any():
        raise ValueError("Expected unique forecasts from the monitored model version.")
    expected_series = {tuple(key) for key in scope["series"]}
    if set(forecasts[KEYS].itertuples(index=False, name=None)) - expected_series:
        raise ValueError("Forecast contains series outside the monitored model scope.")
    offset = (forecasts["date"] - forecasts["origin"]).dt.days
    if (
        not forecasts["origin"].ge(pd.Timestamp(manifest["train_through"])).all()
        or not offset.eq(forecasts["horizon"]).all()
        or not offset.between(1, HORIZON).all()
        or not forecasts["prediction"].between(0, float("inf"), inclusive="left").all()
    ):
        raise ValueError("Invalid dates, horizons, or predictions for this model version.")
    actuals = panel.loc[panel["date"].le(as_of), [*KEYS, "date", "units"]]
    joined = forecasts.merge(actuals.rename(columns={"units": "actual"}), on=[*KEYS, "date"], how="left")
    records, weekdays = [], {}
    expected = HORIZON * len(expected_series)
    for origin, batch in joined.groupby("origin", sort=True):
        previous, streak = weekdays.get(origin.dayofweek, (None, 0))
        matched = batch.dropna(subset=["actual"])
        record = {
            "origin": origin, "evaluation_date": origin + pd.Timedelta(days=HORIZON),
            "matched": len(matched), "expected": expected, "wape_percent": None,
            "mae": None, "bias_percent": None, "bias_units": None,
            "status": "awaiting_actuals" if origin + pd.Timedelta(days=HORIZON) > as_of else "incomplete",
            "threshold_wape": None, "consecutive_breaches": 0,
        }
        complete = len(matched) == expected
        if complete:
            score = metrics(matched, ["origin"]).iloc[0]
            record.update({key: score[key] for key in ("wape_percent", "mae", "bias_percent", "bias_units")})
            record["status"] = "reference_unavailable"
            if reference_wape is not None and pd.notna(score["wape_percent"]):
                threshold = max(reference_wape * (1 + config["relative_wape_increase"]),
                                reference_wape + config["absolute_wape_increase"])
                record["threshold_wape"] = threshold
                breach = score["wape_percent"] > threshold
                consecutive = previous is not None and (origin - previous).days == HORIZON
                streak = (streak if consecutive else 0) + 1 if breach else 0
                record["status"] = "degraded" if streak >= config["consecutive_weeks"] else (
                    "breach" if breach else "healthy"
                )
                record["consecutive_breaches"] = streak
        if record["status"] in {"incomplete", "reference_unavailable", "awaiting_actuals"}:
            streak = 0
        weekdays[origin.dayofweek] = (origin, streak)
        records.append(record)
    return pd.DataFrame(records), joined


def alerts_for(drift, performance, as_of, version):
    timestamp = datetime.now(UTC).isoformat()
    feature_alerts = [
        {"type": "feature_drift", "severity": "warning", "feature": row.feature,
         "p_value": row.p_value, "observed_on": str(as_of.date())}
        for row in drift.itertuples() if row.status == "drift"
    ]
    error_alerts = [
        {"type": "performance_degradation", "severity": "high", "feature": None,
         "wape_percent": row.wape_percent, "observed_on": str(row.evaluation_date.date())}
        for row in performance.itertuples() if row.status == "degraded"
    ]
    return [dict(alert, timestamp=timestamp, model_version=version) for alert in feature_alerts + error_alerts]
