"""Capture an actual synthetic API response and plot its seven-day forecast."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import date


def capture(base, output):
    request = Request(
        base.rstrip("/") + "/forecast",
        data=json.dumps({"store_id": "CA_1", "item_id": "SYNTH_01", "horizon": 7}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    rows = payload["forecasts"]
    if payload["source"] != "synthetic" or len(rows) != 7:
        raise ValueError("This evidence command requires a seven-row synthetic forecast.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "forecast-response.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    labels = [date.fromisoformat(row["date"]).strftime("%b %d") for row in rows]
    values = [row["predicted_sales"] for row in rows]
    figure, axis = plt.subplots(figsize=(9, 4.3), layout="constrained")
    figure.suptitle("Seven-day sales forecast | Synthetic API response", fontsize=15, weight="bold")
    bars = axis.bar(labels, values, width=.6, color="#245a9a")
    axis.bar_label(bars, fmt="%.2f", padding=4)
    axis.set(
        title=f'{payload["store_id"]} / {payload["item_id"]}   ·   {payload["model_version"]}',
        xlabel=f'Forecast dates after {payload["origin"]}', ylabel="Predicted sales (units)",
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)
    axis.set_ylim(0, max(1, max(values) * 1.23))
    figure.savefig(output / "forecast-response.png", dpi=155, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("docs/figures/api"))
    args = parser.parse_args()
    capture(args.base, args.output)
