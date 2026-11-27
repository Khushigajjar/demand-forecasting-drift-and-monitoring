"""Train, evaluate, and replay versioned seven-day forecasts."""

import argparse
import json
import os
import sys
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd

from evaluation.daily import backtest, choose_policy, metrics
from features.daily import FEATURES, build_origins, examples, load_inputs
from models.daily import fit, prediction_rows
from monitoring.daily import DRIFT_FEATURES
from retraining.gate import active_model_path


def settings_from(path):
    with path.open("rb") as source:
        config = tomllib.load(source)
    evaluation, model = config["evaluation"], config["model"]
    for key in ("validation_windows", "test_windows", "min_train_days"):
        minimum = 35 if key == "min_train_days" else 1
        if type(evaluation[key]) is not int or evaluation[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")
    for key, minimum in (("rounds", 1), ("num_leaves", 2), ("seed", 0), ("sparse_nonzero_days", 0)):
        if type(model[key]) is not int or model[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")
    if not 0 < model["learning_rate"] <= 1 or model["sparse_nonzero_days"] > 28:
        raise ValueError("Learning rate must be in (0, 1] and sparse_nonzero_days in [0, 28].")
    return config


def train(panel, calendar, scope, config, output):
    import lightgbm

    now = datetime.now(UTC)
    version = f"{scope['source']}-{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    predictions, labeled = backtest(panel, calendar, scope, config["evaluation"], config["model"], version)
    aggregate = metrics(predictions, ["split", "model"])
    per_series = metrics(predictions, ["split", "model", "store_id", "item_id"])
    per_origin = metrics(predictions, ["split", "model", "origin"])
    selected = choose_policy(aggregate)
    reference_wape = aggregate.loc[
        aggregate["split"].eq("validation") & aggregate["model"].eq(selected), "wape_percent"
    ].iloc[0]
    model = fit(labeled, config["model"])
    origin = panel["date"].max()
    rows = examples(panel, calendar, origin, origin)
    forecasts = prediction_rows(rows, model, config["model"], scope["source"], version)
    manifest = {
        "version": version, "source": scope["source"], "scope": scope, "created_at": now.isoformat(),
        "train_through": str(origin.date()), "recommendation_from_validation": selected,
        "features": FEATURES, "config": config, "lightgbm_version": lightgbm.__version__,
        "training_examples": len(labeled),
        "reference_wape": float(reference_wape) if pd.notna(reference_wape) else None,
    }
    output.mkdir(parents=True, exist_ok=True)
    destination = output / version
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary) / version
        staging.mkdir()
        model.save_model(str(staging / "lightgbm.txt"))
        panel.loc[panel["lag_28"].notna(), ["date", "store_id", "item_id", *DRIFT_FEATURES]].to_csv(
            staging / "drift_reference.csv", index=False,
        )
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for filename, frame in (
            ("backtest", predictions), ("metrics", aggregate), ("metrics_by_series", per_series),
            ("metrics_by_origin", per_origin), ("forecasts", forecasts),
        ):
            frame.to_csv(staging / f"{filename}.csv", index=False)
        staging.rename(destination)
    return destination, aggregate


def forecast_from_artifact(panel, calendar, scope, artifact, as_of=None, *, booster=None):
    from lightgbm import Booster

    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    if manifest["scope"] != scope or manifest["features"] != FEATURES:
        raise ValueError("Artifact data scope or feature schema differs from the requested forecast.")
    origin = pd.Timestamp(as_of) if as_of is not None else panel["date"].max()
    if origin < pd.Timestamp(manifest["train_through"]):
        raise ValueError("Forecast origin precedes this model's training cutoff.")
    rows = examples(panel, calendar, origin, origin)
    model = booster if booster is not None else Booster(model_file=str(artifact / "lightgbm.txt"))
    return prediction_rows(rows, model, manifest["config"]["model"], scope["source"], manifest["version"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("synthetic",), default="synthetic")
    parser.add_argument("--local-db", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", type=Path, default=Path("configs/forecast.toml"))
    training.add_argument("--output", type=Path, default=Path("data/local/model_runs"))
    forecasting = commands.add_parser("forecast")
    artifact_source = forecasting.add_mutually_exclusive_group(required=True)
    artifact_source.add_argument("--artifact", type=Path)
    artifact_source.add_argument("--registry", type=Path)
    forecasting.add_argument("--as-of", type=date.fromisoformat)
    forecasting.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        path = args.local_db or Path(f"data/local/{args.source}.sqlite")
        url = None if args.local_db else os.environ.get("DATABASE_URL")
        scope, frames = load_inputs(path, url)
        if scope["source"] != args.source:
            raise ValueError(f"Database source is {scope['source']}; --source is {args.source}.")
        panel, calendar = build_origins(frames)
        if args.command == "train":
            destination, scores = train(panel, calendar, scope, settings_from(args.config), args.output)
            print(f"Source: {scope['source']}\nArtifacts: {destination}")
            print(scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
        else:
            artifact = args.artifact or active_model_path(args.registry)
            forecasts = forecast_from_artifact(panel, calendar, scope, artifact, args.as_of)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                forecasts.to_csv(args.output, index=False)
            else:
                print(forecasts.to_csv(index=False), end="")
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.exit(1, f"Forecasting failed: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
