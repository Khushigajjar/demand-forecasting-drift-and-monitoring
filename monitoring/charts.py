"""Export static evidence for monitoring reports and GitHub."""

from math import log10

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import pandas as pd


BLUE = "#245a9a"
RED = "#b44232"
TEAL = "#19796e"


def charts(output, drift, performance, gate, source):
    label = "Synthetic replay" if source == "synthetic" else source
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"}):
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
        figure.suptitle(f"{label} | Feature drift and forecast performance", fontsize=15, weight="bold")
        observed = drift.loc[drift["p_value"].notna()].sort_values("p_value", ascending=False)
        axis = axes[0]
        if not observed.empty:
            strength = observed["p_value"].clip(lower=1e-300).map(lambda value: -log10(value))
            axis.barh(observed["feature"].str.replace("_", " "), strength,
                      color=[RED if status == "drift" else BLUE for status in observed["status"]])
            threshold = -log10(observed.iloc[0]["threshold"])
            axis.axvline(threshold, color="#343b47", linestyle="--", label="Alert threshold")
            axis.set_xlim(left=0, right=max(threshold, strength.max()) * 1.15)
            axis.legend(frameon=False, loc="lower right")
        else:
            axis.text(.5, .5, "Insufficient feature observations", ha="center", transform=axis.transAxes)
        axis.set(title="Feature drift by input", xlabel="−log₁₀(KS p-value)")
        axis = axes[1]
        scored = performance.loc[performance["wape_percent"].notna()]
        if not scored.empty:
            axis.plot(scored["evaluation_date"], scored["wape_percent"], marker="o", color=BLUE, label="Weekly WAPE")
            if scored["threshold_wape"].notna().any():
                axis.plot(scored["evaluation_date"], scored["threshold_wape"], linestyle="--",
                          color="#343b47", label="Alert threshold")
            degraded = scored.loc[scored["status"].eq("degraded")]
            if not degraded.empty:
                axis.scatter(degraded["evaluation_date"], degraded["wape_percent"], color=RED, zorder=3,
                             label="Sustained degradation")
            axis.legend(frameon=False)
            axis.xaxis.set_major_formatter(DateFormatter("%b %d"))
            if len(scored) <= 8:
                axis.set_xticks(scored["evaluation_date"])
            axis.tick_params(axis="x", labelrotation=25)
        else:
            axis.text(.5, .5, "Awaiting a complete week of actuals", ha="center", transform=axis.transAxes)
        axis.set(title="Forecast error after actuals arrive", xlabel="Week ending", ylabel="WAPE (%)")
        axis.grid(axis="y", alpha=.2)
        figure.savefig(output / "monitoring.png", dpi=160, facecolor="white")
        plt.close(figure)

        if gate and "scores" in gate:
            scores = pd.DataFrame(gate["scores"]).T
            figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), layout="constrained")
            figure.suptitle(f"{label} | Candidate {gate['status']} on forward validation",
                            fontsize=13, weight="bold")
            for axis, key, title in zip(axes, ("wape_percent", "bias_percent"), ("WAPE (%)", "Signed bias (%)")):
                values = pd.to_numeric(scores.loc[["incumbent", "candidate"], key])
                if values.notna().any():
                    bars = axis.bar(["Incumbent", "Candidate"], values, color=[BLUE, TEAL], width=.54)
                    axis.bar_label(bars, fmt="%.1f", padding=4)
                else:
                    axis.text(.5, .5, "Undefined with zero actual units", ha="center", transform=axis.transAxes)
                axis.margins(y=.20)
                axis.axhline(0, color="#343b47", linewidth=.6)
                axis.set_title(title)
                axis.grid(axis="y", alpha=.2)
                axis.set_axisbelow(True)
            figure.savefig(output / "promotion.png", dpi=160, facecolor="white")
            plt.close(figure)
