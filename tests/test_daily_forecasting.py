from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from evaluation.daily import metrics, split_origins
from features.daily import FEATURES, build_origins, examples, load_inputs
from ingestion.__main__ import ingest
from models.__main__ import forecast_from_artifact, settings_from, train


@pytest.fixture
def inputs(tmp_path):
    path = tmp_path / "fixture.sqlite"
    args = SimpleNamespace(source="synthetic", local_db=path, start=None, end=None)
    assert ingest(args, {"stores": ["CA_1"], "items_per_store": 2, "selection_days": 365}, None) == 0
    return load_inputs(path)


def test_features_and_baseline_ignore_future_sales_and_prices(inputs):
    _, frames = inputs
    panel, calendar = build_origins(frames)
    origin = pd.Timestamp("2025-01-15")
    original = examples(panel, calendar, origin, origin)
    store_rows = original.loc[original["item_id"].eq(original.iloc[0]["item_id"])]
    history = panel.loc[panel["item_id"].eq(store_rows.iloc[0]["item_id"]) & panel["date"].le(origin)]
    last_week = history["units"].tail(7).tolist()
    assert store_rows["seasonal_naive"].tolist() == last_week
    assert store_rows["lag_1"].tolist() == [last_week[-1]] * 7
    assert store_rows["lag_28"].tolist() == [history["units"].iloc[-28]] * 7
    assert store_rows["mean_7"].iloc[0] == pytest.approx(sum(last_week) / 7)
    assert "actual" not in original
    frames["sales"].loc[frames["sales"]["date"].gt("2025-01-15"), "units"] = 5000
    origin_week = calendar.loc[calendar["date"].eq(origin), "retail_week"].iloc[0]
    frames["prices"].loc[frames["prices"]["retail_week"].gt(origin_week), "sell_price"] = 999
    changed_panel, calendar = build_origins(frames)
    changed = examples(changed_panel, calendar, origin, origin)
    pd.testing.assert_frame_equal(original[FEATURES + ["seasonal_naive"]], changed[FEATURES + ["seasonal_naive"]])


def test_chronological_split_and_label_cutoff(inputs):
    scope, frames = inputs
    panel, calendar = build_origins(frames)
    settings = {"validation_windows": 2, "test_windows": 3, "min_train_days": 56}
    windows = split_origins(panel, calendar, scope, settings)
    assert windows["validation"][-1] + pd.Timedelta(days=7) == windows["test"][0]
    assert windows["test"][-1] + pd.Timedelta(days=7) == panel["date"].max()
    cutoff = windows["validation"][0]
    training = examples(panel, calendar, label_cutoff=cutoff)
    assert training["date"].max() == cutoff
    assert training["origin"].max() < cutoff
    with pytest.raises(ValueError, match="Not enough history"):
        split_origins(panel, calendar, scope, {**settings, "test_windows": 8})


def test_metrics_include_zero_demand_and_preserve_bias_sign():
    rows = pd.DataFrame({"model": ["a", "a", "b"], "actual": [0, 4, 0], "prediction": [1, 2, 2]})
    scores = metrics(rows, ["model"]).set_index("model")
    assert scores.loc["a", "mae"] == 1.5
    assert scores.loc["a", "rmse"] == pytest.approx(2.5 ** 0.5)
    assert scores.loc["a", "wape_percent"] == 75
    assert scores.loc["a", "bias_percent"] == -25
    assert pd.isna(scores.loc["b", "wape_percent"])


def test_train_and_reuse_artifact(inputs, tmp_path):
    pytest.importorskip("lightgbm")
    scope, frames = inputs
    panel, calendar = build_origins(frames)
    config = settings_from(Path("configs/forecast.toml"))
    config["model"]["rounds"] = 4
    artifact, scores = train(panel, calendar, scope, config, tmp_path)
    assert set(scores["split"]) == {"validation", "test"}
    forecasts = forecast_from_artifact(panel, calendar, scope, artifact)
    assert len(forecasts) == 28
    assert forecasts["prediction"].ge(0).all()
    assert set(forecasts["method"]) == {"seasonal_naive", "lightgbm"}
    saved = pd.read_csv(artifact / "forecasts.csv", parse_dates=["origin", "date"])
    pd.testing.assert_frame_equal(saved, forecasts.reset_index(drop=True))
    sparse_panel = panel.copy()
    sparse_panel["nonzero_28"] = 0
    sparse = forecast_from_artifact(sparse_panel, calendar, scope, artifact)
    assert set(sparse["method"]) == {"seasonal_naive", "sparse_mean_28"}
