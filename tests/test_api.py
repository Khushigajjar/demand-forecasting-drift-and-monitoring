import json
from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.jobs import Jobs
from api.service import Settings


@pytest.fixture
def configured(tmp_path, monkeypatch):
    artifact, report = tmp_path / "artifact", tmp_path / "report"
    artifact.mkdir()
    report.mkdir()
    scope = {"source": "synthetic", "series": [["CA_1", "SYNTH_01"], ["TX_1", "SYNTH_01"]]}
    manifest = {
        "scope": scope, "source": "synthetic", "version": "synthetic-v1",
        "recommendation_from_validation": "lightgbm", "train_through": "2025-01-01",
        "created_at": "2025-01-02T00:00:00Z",
    }
    (artifact / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifact / "lightgbm.txt").touch()
    (artifact / "metrics.csv").write_text("model,split,mae\nlightgbm,test,1.0\n", encoding="utf-8")
    (report / "forecast_actuals.csv").write_text(
        "source,model_version,store_id,item_id,date,actual,prediction\n"
        "synthetic,previous-v0,CA_1,SYNTH_01,2025-01-15,5,4\n"
        "synthetic,previous-v0,TX_1,SYNTH_01,2025-01-16,,4\n", encoding="utf-8",
    )
    (report / "feature_drift.csv").write_text("feature,status\nlag_7,drift\n", encoding="utf-8")
    (report / "performance.csv").write_text("status,wape_percent\nawaiting_actuals,\n", encoding="utf-8")
    observed = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=14)})
    calendar = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=21)})
    monkeypatch.setattr(
        "api.service.ForecastService.inputs", lambda self: (observed, calendar, scope),
    )
    monkeypatch.setattr("api.service.ForecastService.booster", lambda *args: None)
    monkeypatch.setattr("api.service.ForecastService.check_data", lambda *args: None)
    calls = []

    def forecast(panel, calendar, scope, artifact, origin, *, booster):
        calls.append(origin)
        return pd.DataFrame([
            {
                "source": "synthetic", "model_version": "synthetic-v1", "origin": origin,
                "store_id": store, "item_id": item, "model": "lightgbm", "method": "lightgbm",
                "date": origin + pd.Timedelta(days=horizon), "horizon": horizon, "prediction": 4.25,
            }
            for store, item in scope["series"] for horizon in range(1, 8)
        ])

    monkeypatch.setattr("api.service.forecast_from_artifact", forecast)
    settings = Settings("synthetic", tmp_path / "fixture.sqlite", None, artifact, None, report, tmp_path / "state")
    return settings, calls


def test_health_current_model_and_openapi(configured):
    settings, _ = configured
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json()["model_loaded"]
        current = client.get("/models/current").json()
        assert current["version"] == "synthetic-v1"
        assert current["evaluation_metrics"][0]["mae"] == 1
        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 200
        paths = client.get("/openapi.json").json()["paths"]
        assert set(paths) == {
            "/health", "/forecast", "/models/current", "/monitoring/drift",
            "/monitoring/performance", "/retraining/trigger", "/forecast/{store_id}/{item_id}",
            "/retraining/status/{job_id}",
        }


def test_forecast_filters_and_preserves_first_issuance(configured):
    settings, calls = configured
    with TestClient(create_app(settings)) as client:
        assert client.get("/forecast/CA_1/SYNTH_01").status_code == 404
        response = client.post("/forecast", json={"store_id": "CA_1", "item_id": "SYNTH_01"})
        assert response.status_code == 200
        result = response.json()
        assert result["archived"]
        assert len(result["forecasts"]) == 7
        assert result["forecasts"][0]["date"] == "2025-01-15"
        assert result["forecasts"][-1]["date"] == "2025-01-21"
        assert len(client.post("/forecast", json={}).json()["forecasts"]) == 14
        assert len(calls) == 1
        saved = client.get("/forecast/CA_1/SYNTH_01").json()
        assert saved == result
        assert len(calls) == 1
        assert client.post("/forecast", json={"as_of": "2025-01-02"}).json()["archived"] is False
        assert len(list((settings.state / "issued").glob("*.csv"))) == 1
        assert client.post("/forecast", json={"store_id": "unknown"}).status_code == 404
        assert client.post("/forecast", json={"item_id": "unknown"}).status_code == 404
        assert client.post("/forecast", json={"horizon": 8}).status_code == 422
        assert client.post("/forecast", json={"item_id": "../invalid"}).status_code == 422
        assert client.post("/forecast", json={"as_of": "2025-02-01"}).status_code == 409
        assert client.post("/forecast", json={"as_of": "invalid"}).status_code == 422


def test_monitoring_returns_report_version_and_nulls(configured):
    settings, _ = configured
    with TestClient(create_app(settings)) as client:
        drift = client.get("/monitoring/drift").json()
        assert drift["model_version"] == "previous-v0"
        assert drift["observations"] == [{"feature": "lag_7", "status": "drift"}]
        assert drift["drift_status"] == "drift"
        results = client.get("/monitoring/performance").json()["observations"]
        assert results == [{"status": "awaiting_actuals", "wape_percent": None}]
        scoped = client.get("/monitoring/performance", params={"store_id": "CA_1", "start_date": "2025-01-15"}).json()
        assert scoped["summary"]["rmse"] == 1
        assert scoped["matched_observations"] == 1
        pending = client.get("/monitoring/performance", params={"store_id": "TX_1"}).json()
        assert pending["status"] == "awaiting_actuals" and pending["summary"] is None
        assert client.get("/monitoring/performance?start_date=2025-02-01&end_date=2025-01-01").status_code == 400
    with TestClient(create_app(replace(settings, report=None, artifact=None))) as client:
        assert client.get("/monitoring/drift").status_code == 404
        assert client.get("/models/current").status_code == 503
        assert client.get("/health").status_code == 503


def test_retraining_calls_the_gate_with_archived_forecasts(configured, monkeypatch):
    settings, _ = configured

    def run(panel, calendar, scope, artifact, forecasts, as_of, config, output, registry):
        assert output.parent == settings.state / "runs"
        assert len(forecasts) == 14
        assert as_of == pd.Timestamp("2025-01-14")
        assert config["performance"]["consecutive_weeks"] == 2
        assert registry is None
        output.mkdir(parents=True)
        return [], {"status": "rejected", "accepted": False, "promoted": False}

    monkeypatch.setattr("api.service.run", run)
    with TestClient(create_app(settings)) as client:
        first = client.post("/retraining/trigger")
        assert first.status_code == 202
        assert client.get(f'/retraining/status/{first.json()["job_id"]}').json()["status"] == "blocked"
        assert client.post("/forecast", json={}).status_code == 200
        result = client.post("/retraining/trigger", json={"reason": "Check latest errors"})
        assert result.status_code == 202
        status = client.get(f'/retraining/status/{result.json()["job_id"]}').json()
        assert status["result"]["decision"]["status"] == "rejected"
        assert status["reason"] == "Check latest errors"
        assert status["started_at"] and status["completed_at"]
        assert client.get("/models/current").json()["version"] == "synthetic-v1"
        assert client.get(f"/retraining/status/{'0' * 32}").status_code == 404
        assert Jobs(settings.state / "jobs.sqlite").enqueue("already active")
        assert client.post("/retraining/trigger").status_code == 409


def test_cors_is_configured_by_origin(configured):
    settings, _ = configured
    with TestClient(create_app(replace(settings, cors_origins=("http://localhost:8501",)))) as client:
        allowed = client.options("/forecast", headers={
            "Origin": "http://localhost:8501", "Access-Control-Request-Method": "POST",
        })
        assert allowed.headers["access-control-allow-origin"] == "http://localhost:8501"
