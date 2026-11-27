"""Evaluate a frozen candidate and promote it through a versioned registry."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd

from evaluation.daily import metrics
from features.daily import HORIZON, examples
from models.daily import BOOSTED, fit, predict
from monitoring.daily import DRIFT_FEATURES


def decision(incumbent, candidate, config):
    old, new = incumbent["wape_percent"], candidate["wape_percent"]
    gain = (old - new) / old if pd.notna(old) and pd.notna(new) and old > 0 else None
    bias_increase = abs(candidate["bias_percent"]) - abs(incumbent["bias_percent"])
    accepted = (
        gain is not None and gain >= config["minimum_relative_wape_gain"]
        and new < old and bias_increase <= config["maximum_absolute_bias_increase"]
    )
    return {
        "accepted": bool(accepted), "relative_wape_gain": gain,
        "absolute_bias_increase": float(bias_increase) if pd.notna(bias_increase) else None,
    }


def promote(registry, incumbent, candidate):
    registry.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(registry, isolation_level="IMMEDIATE") as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("CREATE TABLE IF NOT EXISTS active_model (id INTEGER PRIMARY KEY, path TEXT NOT NULL)")
        connection.execute("INSERT OR IGNORE INTO active_model VALUES (1, ?)", (str(incumbent.resolve()),))
        result = connection.execute(
            "UPDATE active_model SET path = ? WHERE id = 1 AND path = ?",
            (str(candidate.resolve()), str(incumbent.resolve())),
        )
        return result.rowcount == 1


def active_model_path(registry):
    if not registry.is_file():
        raise ValueError("Model registry does not exist.")
    with sqlite3.connect(registry) as connection:
        row = connection.execute("SELECT path FROM active_model WHERE id = 1").fetchone()
    if row is None:
        raise ValueError("Model registry has no active version.")
    return Path(row[0])


def evaluate_candidate(panel, calendar, artifact, manifest, training_cutoff, as_of, config, output):
    days = config["validation_weeks"] * HORIZON
    end = training_cutoff + pd.Timedelta(days=days)
    report = {
        "incumbent_version": manifest["version"], "training_cutoff": str(training_cutoff.date()),
        "validation_end": str(end.date()), "status": "awaiting_validation", "accepted": False,
    }
    if end > min(as_of, panel["date"].max()):
        return report, None
    if training_cutoff <= pd.Timestamp(manifest["train_through"]):
        raise ValueError("Candidate requires newer training data than the incumbent.")
    import lightgbm

    settings = manifest["config"]["model"]
    labeled = examples(panel, calendar, label_cutoff=training_cutoff)
    candidate = fit(labeled, settings)
    incumbent = lightgbm.Booster(model_file=str(artifact / "lightgbm.txt"))
    batches = []
    for offset in range(0, days, HORIZON):
        origin = training_cutoff + pd.Timedelta(days=offset)
        rows = examples(panel, calendar, origin, origin, label_cutoff=end)
        if len(rows) != HORIZON * len(manifest["scope"]["series"]):
            raise ValueError("Incomplete candidate validation week.")
        batches.append(pd.concat([
            rows[["origin", "date", "store_id", "item_id", "actual"]].assign(policy=policy, prediction=values)
            for policy, values in (
                ("incumbent", predict(rows, incumbent, settings)[manifest["recommendation_from_validation"]][0]),
                ("candidate", predict(rows, candidate, settings)[BOOSTED][0]),
            )
        ], ignore_index=True))
    scored = pd.concat(batches, ignore_index=True)
    scores = metrics(scored, ["policy"]).set_index("policy")
    report.update(decision(scores.loc["incumbent"], scores.loc["candidate"], config))
    report["status"] = "accepted" if report["accepted"] else "rejected"
    report["scores"] = json.loads(scores.to_json(orient="index"))
    scores.to_csv(output / "promotion_metrics.csv")
    scored.to_csv(output / "promotion_predictions.csv", index=False)
    version = f"{manifest['source']}-candidate-{uuid4().hex[:10]}"
    report["candidate_version"] = version
    new_manifest = {
        **manifest, "version": version, "train_through": str(training_cutoff.date()),
        "created_at": datetime.now(UTC).isoformat(), "training_examples": len(labeled),
        "recommendation_from_validation": BOOSTED, "parent_version": manifest["version"],
        "reference_wape": report["scores"]["candidate"]["wape_percent"],
        "lightgbm_version": lightgbm.__version__,
    }
    bundle = output / version
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary) / version
        staging.mkdir()
        candidate.save_model(str(staging / "lightgbm.txt"))
        (staging / "manifest.json").write_text(json.dumps(new_manifest, indent=2) + "\n", encoding="utf-8")
        panel.loc[
            panel["date"].le(training_cutoff) & panel["lag_28"].notna(),
            ["date", "store_id", "item_id", *DRIFT_FEATURES],
        ].to_csv(staging / "drift_reference.csv", index=False)
        staging.rename(bundle)
    return report, bundle
