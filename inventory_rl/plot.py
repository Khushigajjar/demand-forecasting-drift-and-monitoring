"""Render the held-out comparison from the experiment summary."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(summary, output):
    report = json.loads(summary.read_text(encoding="utf-8"))
    policies = [report["policies"][name] for name in ("order_up_to", "q_learning")]
    measures = (
        ("total_cost", "Simulated cost", "{:,.0f}"),
        ("fill_rate_percent", "Demand filled (%)", "{:.2f}"),
        ("stockout_sku_weeks", "Stockout SKU-weeks", "{:.0f}"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    figure.suptitle(f"Weekly replenishment | Held-out comparison across {report['sku_count']} SKUs",
                    fontsize=14, weight="bold")
    for axis, (field, title, formatting) in zip(axes, measures, strict=True):
        values = [policy[field] or 0 for policy in policies]
        bars = axis.bar(["Order-up-to", "Q-learning"], values, color=["#355b85", "#198177"], width=.55)
        axis.bar_label(bars, labels=[
            formatting.format(value) if policy[field] is not None else "N/A"
            for policy, value in zip(policies, values, strict=True)
        ], padding=4)
        axis.set_title(title)
        axis.set_ylim(0, max(values) * 1.18 if any(values) else 1)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("rl_results/summary.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures/inventory-rl.png"))
    args = parser.parse_args()
    plot(args.summary, args.output)
