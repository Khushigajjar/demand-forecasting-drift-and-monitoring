"""Monitor issued forecasts and optionally promote a validated candidate."""

import argparse
import json
import os
import tomllib
from datetime import date
from pathlib import Path

import pandas as pd

from features.daily import build_origins, load_inputs
from monitoring.charts import charts
from monitoring.daily import alerts_for, drift_report, performance_report, window
from retraining.gate import evaluate_candidate, promote


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_config(config):
    drift, performance, gate = (config[key] for key in ("drift", "performance", "promotion"))
    for settings, names in (
        (drift, ("reference_days", "current_days", "min_samples")),
        (performance, ("consecutive_weeks",)),
        (gate, ("validation_weeks",)),
    ):
        for name in names:
            if type(settings[name]) is not int or settings[name] < 1:
                raise ValueError(f"{name} must be a positive integer.")
    if not 0 < drift["ks_threshold"] < 1 or not 0 < gate["minimum_relative_wape_gain"] <= 1:
        raise ValueError("KS threshold and promotion gain must be valid positive proportions.")
    for settings, names in (
        (performance, ("relative_wape_increase", "absolute_wape_increase")),
        (gate, ("maximum_absolute_bias_increase",)),
    ):
        for name in names:
            if not 0 <= settings[name] < float("inf"):
                raise ValueError(f"{name} must be finite and nonnegative.")


def run(panel, calendar, scope, artifact, forecasts, as_of, config, output, registry=None):
    check_config(config)
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    if manifest["scope"] != scope:
        raise ValueError("Monitoring database does not match the artifact scope.")
    cutoff = pd.Timestamp(manifest["train_through"])
    if as_of <= cutoff:
        raise ValueError("Monitoring needs a date after the incumbent training cutoff.")
    output.mkdir(parents=True, exist_ok=True)
    if not (artifact / "drift_reference.csv").is_file():
        raise ValueError("This older artifact has no frozen drift reference. Run training again.")
    reference = pd.read_csv(artifact / "drift_reference.csv", parse_dates=["date"])
    reference = reference.loc[reference["date"].between(
        cutoff - pd.Timedelta(days=config["drift"]["reference_days"] - 1), cutoff,
    )]
    current = window(panel, min(as_of, panel["date"].max()), config["drift"]["current_days"])
    current = current.loc[current["date"].gt(cutoff)]
    drift = drift_report(reference, current, config["drift"], output)
    drift["as_of"] = as_of.date()
    performance, matched = performance_report(
        forecasts, panel, scope, manifest, as_of, config["performance"], manifest["reference_wape"],
    )
    drift.to_csv(output / "feature_drift.csv", index=False)
    performance.to_csv(output / "performance.csv", index=False)
    matched.to_csv(output / "forecast_actuals.csv", index=False)
    alerts = alerts_for(drift, performance, as_of, manifest["version"])
    write_json(output / "alerts.json", alerts)

    gate = {"status": "no_performance_trigger", "accepted": False, "promoted": False}
    degraded = performance.loc[performance["status"].eq("degraded")]
    if not degraded.empty:
        trigger = degraded.iloc[0]["evaluation_date"]
        try:
            gate, candidate = evaluate_candidate(
                panel, calendar, artifact, manifest, trigger, as_of, config["promotion"], output,
            )
            gate["promoted"] = bool(gate["accepted"] and registry and promote(registry, artifact, candidate))
            if gate["accepted"] and registry and not gate["promoted"]:
                gate["promotion_status"] = "registry_incumbent_changed"
        except Exception as exc:
            write_json(output / "retraining.json", {"status": "failed", "promoted": False, "error": str(exc)})
            charts(output, drift, performance, None, scope["source"])
            raise
    write_json(output / "retraining.json", gate)
    charts(output, drift, performance, gate, scope["source"])
    return alerts, gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("synthetic",), default="synthetic")
    parser.add_argument("--local-db", type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--forecasts", required=True, type=Path, nargs="+")
    parser.add_argument("--as-of", type=date.fromisoformat)
    parser.add_argument("--config", type=Path, default=Path("configs/monitoring.toml"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--promote-registry", type=Path)
    args = parser.parse_args()
    try:
        path = args.local_db or Path(f"data/local/{args.source}.sqlite")
        scope, frames = load_inputs(path, None if args.local_db else os.environ.get("DATABASE_URL"))
        if scope["source"] != args.source:
            raise ValueError("Selected data source does not match the database.")
        panel, calendar = build_origins(frames)
        forecasts = pd.concat([pd.read_csv(path, parse_dates=["origin", "date"]) for path in args.forecasts])
        with args.config.open("rb") as source:
            config = tomllib.load(source)
        alerts, gate = run(
            panel, calendar, scope, args.artifact, forecasts, pd.Timestamp(args.as_of or panel["date"].max()),
            config, args.output, args.promote_registry,
        )
        print(f"{len(alerts)} alerts. Retraining: {gate['status']}. Reports: {args.output}")
    except Exception as exc:
        parser.exit(1, f"Monitoring failed: {exc}\n")


if __name__ == "__main__":
    main()
