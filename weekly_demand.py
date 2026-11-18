"""Replay weekly transaction demand, forecast monitoring, and stock decisions."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import mean


WEEK = timedelta(days=7)
MODELS = ("naive", "mean_4", "weighted_4", "median_8")
VALIDATION_WEEKS = 8
MIN_HISTORY = 24


def load_weeks(path):
    counts = defaultdict(Counter)
    first = last = None
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            day = date.fromisoformat(row["Date_of_Sale"])
            week = day - timedelta(days=day.weekday())
            counts[row["SKU"]][week] += 1
            first = day if first is None else min(first, day)
            last = day if last is None else max(last, day)
    if first is None:
        raise ValueError("The sales file has no transactions.")
    start = first + timedelta(days=(-first.weekday()) % 7)
    weeks = [start + i * WEEK for i in range(((last - start).days + 1) // 7)]
    return weeks, counts


def forecast(model, history):
    if model == "naive":
        return history[-1]
    if model == "mean_4":
        return mean(history[-4:])
    if model == "weighted_4":
        return sum(weight * value for weight, value in enumerate(history[-4:], 1)) / 10
    ordered = sorted(history[-8:])
    return mean(ordered[3:5])


def choose_model(history):
    scores = {}
    for model in MODELS:
        scores[model] = mean(
            abs(history[i] - forecast(model, history[:i]))
            for i in range(len(history) - VALIDATION_WEEKS, len(history))
        )
    winner = min(scores, key=scores.get)
    return winner, scores


def replay(weeks, counts, start):
    detail, events = [], []
    comparisons = defaultdict(list)
    for sku, counts_by_week in sorted(counts.items()):
        series = [counts_by_week[week] for week in weeks]
        if not any(series[:start]):
            continue
        active, scores = choose_model(series[:start])
        initial_model = active
        error_reference = max(scores[active], 1)
        demand_reference = max(mean(series[:start]), 1)
        buffer = math.ceil(math.sqrt(demand_reference))
        excess_limit = math.ceil(demand_reference) + buffer
        stock = dict.fromkeys(("adaptive", "naive"), math.ceil(demand_reference) + buffer)
        arrivals = dict.fromkeys(stock, 0)
        errors = []
        consecutive = 0
        for i in range(start, len(weeks)):
            history, actual = series[:i], series[i]
            fixed = {model: forecast(model, history) for model in MODELS}
            for model, prediction in fixed.items():
                comparisons[model].append((actual, prediction))
            comparisons["initial_selection_without_retraining"].append((actual, fixed[initial_model]))
            predictions = {"adaptive": fixed[active], "naive": fixed["naive"]}
            errors.append(abs(actual - predictions["adaptive"]))
            rolling_mae = mean(errors[-4:]) if len(errors) >= 4 else None
            current = series[:i + 1]
            recent, reference = mean(current[-4:]), mean(current[-16:-4])
            demand_shift = (recent - reference) / max(reference, 1)
            for policy, prediction in predictions.items():
                opening = stock[policy] + arrivals[policy]
                order = max(0, math.ceil(2 * prediction) + buffer - opening)
                unmet = max(actual - opening, 0)
                closing = max(opening - actual, 0)
                detail.append({
                    "week": weeks[i], "sku": sku, "policy": policy,
                    "model": active if policy == "adaptive" else "naive",
                    "actual": actual, "prediction": prediction, "opening_stock": opening,
                    "order_for_next_week": order, "closing_stock": closing,
                    "unmet_demand": unmet, "stockout_flag": opening < prediction,
                    "overstock_flag": opening - prediction > excess_limit,
                    "simulated_excess_stock": closing > excess_limit,
                    "rolling_mae": rolling_mae if policy == "adaptive" else None,
                    "error_reference": error_reference if policy == "adaptive" else None,
                    "demand_shift": demand_shift, "data_drift_flag": abs(demand_shift) >= 0.30,
                })
                stock[policy], arrivals[policy] = closing, order

            consecutive = consecutive + 1 if rolling_mae is not None and rolling_mae > 1.5 * error_reference else 0
            if consecutive == 2:
                candidate, scores = choose_model(current)
                accepted = scores[candidate] < 0.95 * scores[active]
                events.append({
                    "observed_week": weeks[i], "sku": sku, "incumbent": active,
                    "candidate": candidate, "incumbent_validation_mae": scores[active],
                    "candidate_validation_mae": scores[candidate], "accepted": accepted,
                })
                if accepted:
                    active = candidate
                    error_reference = max(scores[active], 1)
                    errors.clear()
                consecutive = 0
    return detail, events, comparisons


def accuracy(pairs):
    errors = [abs(actual - prediction) for actual, prediction in pairs]
    percentage_errors = [
        abs(actual - prediction) / actual for actual, prediction in pairs if actual > 0
    ]
    return {
        "sku_weeks": len(pairs), "mae": mean(errors),
        "rmse": math.sqrt(mean(error ** 2 for error in errors)),
        "mape_percent": 100 * mean(percentage_errors) if percentage_errors else None,
        "mape_sku_weeks": len(percentage_errors),
    }


def summarize(detail):
    report = {}
    for policy in ("adaptive", "naive"):
        rows = [row for row in detail if row["policy"] == policy]
        report[policy] = {
            **accuracy([(row["actual"], row["prediction"]) for row in rows]),
            "simulated_stockout_sku_weeks": sum(row["unmet_demand"] > 0 for row in rows),
            "simulated_excess_stock_sku_weeks": sum(row["simulated_excess_stock"] for row in rows),
        }
    return report


def weekly_risk(detail):
    totals = defaultdict(Counter)
    for row in detail:
        total = totals[row["week"], row["policy"]]
        total["stockout_flagged_skus"] += row["stockout_flag"]
        total["overstock_flagged_skus"] += row["overstock_flag"]
        total["risk_flagged_skus"] += row["stockout_flag"] or row["overstock_flag"]
        total["simulated_stockout_skus"] += row["unmet_demand"] > 0
        total["simulated_excess_stock_skus"] += row["simulated_excess_stock"]
    return [dict(week=week, policy=policy, **counts) for (week, policy), counts in sorted(totals.items())]


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", type=Path, default=Path("data/raw/sales_with_sku.csv"))
    parser.add_argument("--output", type=Path, default=Path("weekly_results"))
    parser.add_argument("--holdout-weeks", type=int, default=20)
    args = parser.parse_args()
    weeks, counts = load_weeks(args.sales)
    start = len(weeks) - args.holdout_weeks
    if args.holdout_weeks < 1 or start < MIN_HISTORY:
        parser.error(f"Provide a positive holdout and at least {MIN_HISTORY} earlier complete weeks.")
    detail, events, comparisons = replay(weeks, counts, start)
    if not detail:
        parser.error("No SKU has transactions before the holdout.")
    report = summarize(detail)
    report["comparison_models"] = {model: accuracy(pairs) for model, pairs in comparisons.items()}
    report["holdout"] = {"first_week": str(weeks[start]), "last_week": str(weeks[-1])}
    report["retraining_attempts"] = len(events)
    report["model_switches"] = sum(event["accepted"] for event in events)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "sku_weeks.csv", detail, detail[0].keys())
    risk = weekly_risk(detail)
    write_csv(args.output / "weekly_risk.csv", risk, risk[0].keys())
    write_csv(args.output / "retraining.csv", events, (
        "observed_week", "sku", "incumbent", "candidate", "incumbent_validation_mae",
        "candidate_validation_mae", "accepted",
    ))
    result = json.dumps(report, indent=2) + "\n"
    (args.output / "summary.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
