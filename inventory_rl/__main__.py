"""Train and evaluate a tabular Q-learning replenishment policy."""

import argparse
import csv
import json
import math
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from weekly_demand import load_weeks


TARGETS = (0.0, 1.0, 1.5, 2.0, 2.25, 2.5, 3.0, 3.5)
COVERAGE_BINS = (0.35, 0.75, 1.0, 1.25, 1.6, 2.0, 2.6, 3.5)
TREND_BINS = (0.9, 1.1)
MIN_HISTORY = 8
HOLDOUT = 12
EPISODE_WEEKS = 12


def step(opening, order, demand):
    """Serve demand from opening stock. A new order arrives the following week."""
    closing = max(opening - demand, 0)
    lost = max(demand - opening, 0)
    cost = closing + 5 * lost + 2 * (order > 0)
    return closing + order, closing, lost, cost


def signals(history):
    recent = max(mean(history[-4:]), 1)
    trend = recent / max(mean(history[-8:]), 1)
    return recent, trend


def state(opening, recent, trend):
    return bisect_right(COVERAGE_BINS, opening / recent), bisect_right(TREND_BINS, trend)


def order_to(opening, target):
    return max(0, math.ceil(target) - opening)


def greedy(values):
    # Resolve equal Q values toward roughly two weeks of stock.
    return max(range(len(TARGETS)), key=lambda action: (values[action], -abs(TARGETS[action] - 2.25)))


def train(training, episodes, seed):
    random = Random(seed)
    table = defaultdict(lambda: [0.0] * len(TARGETS))
    visits = defaultdict(int)
    identifiers = sorted(training)
    rewards = []
    for episode in range(episodes):
        series = training[random.choice(identifiers)]
        begin = random.randint(MIN_HISTORY, len(series) - EPISODE_WEEKS)
        opening = math.ceil(signals(series[:begin])[0])
        epsilon = max(0.05, 0.8 * (1 - episode / episodes))
        total = 0.0
        for index in range(begin, begin + EPISODE_WEEKS):
            recent, trend = signals(series[:index])
            current = state(opening, recent, trend)
            action = random.randrange(len(TARGETS)) if random.random() < epsilon else greedy(table[current])
            order = order_to(opening, recent * TARGETS[action])
            next_opening, _, _, cost = step(opening, order, series[index])
            reward = -cost / recent
            # Each episode samples a segment of a continuing inventory process.
            next_state = state(next_opening, *signals(series[:index + 1]))
            visits[current, action] += 1
            rate = 0.4 / (1 + visits[current, action] / 50) ** 0.65
            table[current][action] += rate * (reward + 0.92 * max(table[next_state]) - table[current][action])
            opening = next_opening
            total += reward
        rewards.append(total)
    return dict(table), rewards


def evaluate(series_by_sku, weeks, cutoff, table):
    rows = []
    for sku, series in series_by_sku.items():
        opening_stock = math.ceil(signals(series[:cutoff])[0])
        for policy in ("q_learning", "order_up_to"):
            opening = opening_stock
            for index in range(cutoff, len(weeks)):
                recent, trend = signals(series[:index])
                if policy == "q_learning":
                    values = table.get(state(opening, recent, trend))
                    target = recent * TARGETS[greedy(values)] if values is not None else 2 * recent + math.sqrt(recent)
                else:
                    target = 2 * recent + math.sqrt(recent)
                order = order_to(opening, target)
                demand = series[index]
                next_opening, closing, lost, cost = step(opening, order, demand)
                rows.append({
                    "week": weeks[index].isoformat(), "sku": sku, "policy": policy,
                    "demand": demand, "opening_stock": opening, "order": order,
                    "closing_stock": closing, "lost_demand": lost, "cost": cost,
                })
                opening = next_opening
    return rows


def summarize(rows):
    result = {}
    for policy in ("q_learning", "order_up_to"):
        selected = [row for row in rows if row["policy"] == policy]
        demand = sum(row["demand"] for row in selected)
        lost = sum(row["lost_demand"] for row in selected)
        result[policy] = {
            "total_cost": sum(row["cost"] for row in selected),
            "fill_rate_percent": 100 * (demand - lost) / demand if demand else None,
            "stockout_sku_weeks": sum(row["lost_demand"] > 0 for row in selected),
            "average_ending_stock": mean(row["closing_stock"] for row in selected),
            "lost_demand": lost,
        }
    return result


def experiment(path, output, episodes, seed):
    weeks, counts = load_weeks(path)
    cutoff = len(weeks) - HOLDOUT
    required_weeks = MIN_HISTORY + EPISODE_WEEKS + HOLDOUT
    if len(weeks) < required_weeks:
        raise ValueError(f"Provide at least {required_weeks} complete weeks of transactions.")
    series = {sku: [counts[sku][week] for week in weeks] for sku in sorted(counts)}
    training = {sku: values[:cutoff] for sku, values in series.items() if any(values[:cutoff])}
    if not training:
        raise ValueError("No product has transactions in the training period.")
    table, rewards = train(training, episodes, seed)
    rows = evaluate({sku: series[sku] for sku in training}, weeks, cutoff, table)
    result = {
        "seed": seed, "episodes": episodes, "sku_count": len(training),
        "training_through_week": weeks[cutoff - 1].isoformat(),
        "test_first_week": weeks[cutoff].isoformat(), "test_last_week": weeks[-1].isoformat(),
        "policies": summarize(rows),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (output / "q_table.json").write_text(json.dumps({
        "targets": TARGETS, "coverage_bins": COVERAGE_BINS, "trend_bins": TREND_BINS,
        "states": [{"state": key, "action_values": values} for key, values in sorted(table.items())],
    }, indent=2) + "\n", encoding="utf-8")
    with (output / "holdout.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "normalized_return"])
        writer.writerows(enumerate(rewards, 1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", type=Path, default=Path("data/raw/sales_with_sku.csv"))
    parser.add_argument("--output", type=Path, default=Path("rl_results"))
    parser.add_argument("--episodes", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    try:
        report = experiment(args.sales, args.output, args.episodes, args.seed)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Experiment failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
