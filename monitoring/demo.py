"""Replay a controlled synthetic shift and export GitHub-ready charts."""

import argparse
import shutil
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from features.daily import build_origins, load_inputs
from ingestion.__main__ import ingest
from models.__main__ import forecast_from_artifact, settings_from, train
from monitoring.__main__ import run


def replay(output):
    with TemporaryDirectory() as temporary:
        database = Path(temporary) / "synthetic.sqlite"
        args = argparse.Namespace(source="synthetic", local_db=database, start=None, end=None)
        scope = {"stores": ["CA_1", "TX_1"], "items_per_store": 4, "selection_days": 300}
        if ingest(args, scope, None):
            raise ValueError("Could not load the synthetic replay fixture.")
        scope, frames = load_inputs(database)

    latest = pd.Timestamp(frames["sales"]["date"].max())
    initial = latest - pd.Timedelta(days=35)
    initial_text = initial.date().isoformat()
    original = {**frames, "sales": frames["sales"].loc[frames["sales"]["date"].le(initial_text)]}
    panel, calendar = build_origins(original)
    artifact, _ = train(panel, calendar, scope, settings_from(Path("configs/forecast.toml")), output / "models")

    frames["sales"].loc[frames["sales"]["date"].gt(initial_text), "units"] += 8
    initial_week = int(calendar.loc[calendar["date"].eq(initial), "retail_week"].iloc[0])
    prices = frames["prices"].copy()
    prices["sell_price"] = prices["sell_price"].astype(float)
    prices.loc[prices["retail_week"].gt(initial_week), "sell_price"] *= 1.35
    panel, calendar = build_origins({**frames, "prices": prices})
    forecasts = pd.concat([
        forecast_from_artifact(panel, calendar, scope, artifact, origin)
        for origin in pd.date_range(initial, latest, freq="7D")
    ])
    with Path("configs/monitoring.toml").open("rb") as source:
        config = tomllib.load(source)
    report = output / "report"
    alerts, gate = run(panel, calendar, scope, artifact, forecasts, latest, config, report,
                       output / f"{artifact.name}-registry.sqlite")
    print(f"Synthetic replay generated {len(alerts)} alerts. Candidate: {gate['status']}.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/local/monitoring_demo"))
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    report = replay(args.output)
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        for image in report.glob("*.png"):
            shutil.copyfile(image, args.figures / image.name)


if __name__ == "__main__":
    main()
