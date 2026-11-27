from pathlib import Path

import pandas as pd
import pytest

from monitoring.daily import DRIFT_FEATURES, drift_report, performance_report
from retraining.gate import active_model_path, decision, evaluate_candidate, promote


def test_performance_requires_consecutive_complete_weeks():
    origins = pd.date_range("2025-01-01", periods=3, freq="7D")
    forecasts = pd.DataFrame([
        ("A", "B", origin, origin + pd.Timedelta(days=horizon), horizon, "synthetic", "lightgbm", "v1", 2)
        for origin in origins for horizon in range(1, 8)
    ], columns=["store_id", "item_id", "origin", "date", "horizon", "source", "model", "model_version", "prediction"])
    observed = forecasts[["store_id", "item_id", "date"]].assign(units=10)
    scope = {"source": "synthetic", "series": [["A", "B"]]}
    manifest = {"version": "v1", "train_through": "2025-01-01", "recommendation_from_validation": "lightgbm"}
    config = {"relative_wape_increase": .25, "absolute_wape_increase": 5, "consecutive_weeks": 2}
    report, joined = performance_report(forecasts, observed, scope, manifest, origins[-1], config, 20)
    assert report["status"].tolist() == ["breach", "degraded", "awaiting_actuals"]
    assert report["wape_percent"].iloc[:2].tolist() == [80, 80]
    assert joined["actual"].isna().sum() == 7
    gapped, _ = performance_report(
        forecasts.loc[forecasts["origin"].ne(origins[1])], observed, scope, manifest, pd.Timestamp("2025-01-22"),
        config, 20,
    )
    assert gapped["status"].tolist() == ["breach", "breach"]


def test_evidently_distinguishes_shift_and_stability(tmp_path):
    pytest.importorskip("evidently")
    reference = pd.DataFrame({feature: range(25) for feature in DRIFT_FEATURES})
    current = reference.copy()
    current["origin_price"] += 100
    result = drift_report(reference, current, {"min_samples": 20, "ks_threshold": .05}, tmp_path)
    status = result.set_index("feature")["status"]
    assert status["origin_price"] == "drift"
    assert status["lag_7"] == "stable"
    assert (tmp_path / "evidently.html").is_file()


def test_promotion_rules_and_compare_and_swap(tmp_path):
    config = {"minimum_relative_wape_gain": .05, "maximum_absolute_bias_increase": 5}
    incumbent = {"wape_percent": 30, "bias_percent": 2}
    assert not decision(incumbent, {"wape_percent": 31, "bias_percent": 0}, config)["accepted"]
    assert not decision(incumbent, {"wape_percent": 20, "bias_percent": 10}, config)["accepted"]
    assert decision(incumbent, {"wape_percent": 20, "bias_percent": 4}, config)["accepted"]
    registry = tmp_path / "test.sqlite"
    assert promote(registry, Path("v1"), Path("v2"))
    assert not promote(registry, Path("v1"), Path("stale_candidate"))
    assert active_model_path(registry) == Path("v2").resolve()
    assert promote(registry, Path("v2"), Path("v3"))


def test_gate_waits_until_all_forward_validation_actuals_exist(tmp_path):
    cutoff = pd.Timestamp("2025-01-15")
    panel = pd.DataFrame({"date": [cutoff + pd.Timedelta(days=13)]})
    report, bundle = evaluate_candidate(
        panel, None, None, {"version": "v1"}, cutoff, cutoff + pd.Timedelta(days=14),
        {"validation_weeks": 2}, tmp_path,
    )
    assert report["status"] == "awaiting_validation"
    assert report["validation_end"] == "2025-01-29"
    assert bundle is None
    assert not list(tmp_path.iterdir())
