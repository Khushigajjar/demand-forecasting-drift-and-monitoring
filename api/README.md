# Forecasting API

The API reads Phase 1 sales, calendar and price data, runs Phase 2 inference with a saved model, and serves Phase 3 monitoring reports. Retraining goes through the same sustained-error trigger and forward validation gate as the monitoring CLI. [Architecture diagram](../docs/figures/api/architecture.md)

## Run locally with synthetic data

From the project root using Python 3.11 or newer:

```powershell
python -m pip install -r requirements.txt
python -m ingestion --source synthetic
python -m models --source synthetic train
$env:RETAIL_SOURCE = "synthetic"
$env:RETAIL_MODEL_ARTIFACT = (Get-ChildItem data/local/model_runs -Directory -Filter "synthetic-*" |
    Sort-Object Name -Descending | Select-Object -First 1).FullName
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs), [ReDoc](http://127.0.0.1:8000/redoc), or the [OpenAPI schema](http://127.0.0.1:8000/openapi.json). For a screenshot, expand **POST /forecast**, select **Try it out**, set the body to the synthetic example below, and capture the response together with its status code.

## Endpoints

| Method | Endpoint | Behavior |
|---|---|---|
| GET | `/health` | API version, model loading, artifact accessibility, and ingestion readiness. Unready dependencies yield 503. |
| POST | `/forecast` | Seven daily forecasts per selected series. Accepts `horizon: 7`, optional store and item filters, and an optional observed `as_of` date. |
| GET | `/forecast/{store_id}/{item_id}` | Latest saved forecast for the series with version and generation timestamp. |
| GET | `/models/current` | Active policy, model type, version, training timestamp and cutoff, artifact status, and available evaluation metrics. |
| GET | `/monitoring/drift` | Latest report timestamp, overall status, feature results, dataset counts, and Evidently report availability. |
| GET | `/monitoring/performance` | MAE, RMSE, WAPE, signed bias, evaluation dates and observation counts. Accepts `start_date`, `end_date`, `store_id` and `item_id`. |
| POST | `/retraining/trigger` | Queue evaluation. Returns 202 with a durable job ID and the recorded reason. |
| GET | `/retraining/status/{job_id}` | Job state, timestamps, candidate outcome, and promotion decision when available. |

## Example requests

```bash
base=http://127.0.0.1:8000
curl "$base/health"
curl --json '{"store_id":"CA_1","item_id":"SYNTH_01","horizon":7}' "$base/forecast"
curl "$base/forecast/CA_1/SYNTH_01"
curl "$base/models/current"
curl "$base/monitoring/drift"
curl "$base/monitoring/performance?store_id=CA_1&start_date=2025-02-01"
curl --json '{"reason":"Review sustained forecast error"}' "$base/retraining/trigger"
curl "$base/retraining/status/JOB_ID"
```

Health response from the synthetic setup:

```json
{
  "status": "ok",
  "source": "synthetic",
  "api_version": "1.1",
  "model_loaded": true,
  "artifact_paths_accessible": true,
  "data_available": true
}
```

The [captured forecast response](../docs/figures/api/forecast-response.json) contains all seven dates with predictions in units. Each latest-origin request preserves the first issuance for that model version and origin. Earlier-origin requests are previews and do not enter monitoring history. The saved-forecast endpoint reads stored predictions only.

Generate the synthetic monitoring report before starting or restarting the API:

```powershell
python -m monitoring.demo
$env:RETAIL_MONITORING_REPORT = "data/local/monitoring_demo/report"
```

The monitoring routes return 404 until a report is available. Reports carry the version that issued the forecasts, which may differ from the active model. Performance filters apply to matched forecast observations by target date. Filtered responses include a summary for the selection. Unfiltered responses also include the weekly monitoring observations. When no actuals are available, the summary is `null` and the status describes whether the selection is awaiting actuals or contains no matching forecasts.

A retraining request can be accepted before new actuals arrive. In that case the durable job will move to `blocked` and explain what it needs. The SQLite queue accepts one active job at a time and marks interrupted jobs as failed when the service restarts. Use one Uvicorn worker per API state directory. Promotion is opt-in and still requires the Phase 3 gate. Reversed date filters return 400, unknown resources return 404, overlapping jobs return 409, and invalid identifiers or horizons return 422.

## Environment

Copy `.env.example` for Compose. When running Uvicorn directly, set the variables in your shell.

| Variable | Purpose |
|---|---|
| `RETAIL_SOURCE` | Defaults to `synthetic` for the daily forecasting demo |
| `RETAIL_LOCAL_DB`, `DATABASE_URL` | Ingestion data. An explicit local path takes precedence. |
| `RETAIL_MODEL_ARTIFACT` | Initial model artifact directory |
| `RETAIL_MODEL_REGISTRY` | Optional SQLite registry. An active entry takes precedence over the initial bundle. |
| `RETAIL_MONITORING_REPORT` | Optional starting report directory |
| `RETAIL_API_STATE` | Saved forecasts, job database and completed reports. Defaults to `data/local/api/<source>/`. |
| `RETAIL_ISSUED_FORECASTS` | Optional directory of previously issued forecast CSVs |
| `RETAIL_CORS_ORIGINS` | Comma-separated browser origins allowed to call the API |
| `RETAIL_ENABLE_PROMOTION` | Set to `1` and set a registry path to apply accepted promotions |

## Docker Compose

With Docker available, copy `.env.example` to `.env`, set a local PostgreSQL password, and configure `RETAIL_MODEL_ARTIFACT` with a path visible inside the container. A relative path under `data/local/` works for the mounted model artifacts.

```powershell
docker compose build api
docker compose run --rm api python -m ingestion --source synthetic
docker compose run --rm api python -m models --source synthetic train
# Set RETAIL_MODEL_ARTIFACT in .env to the model directory printed by training.
docker compose up -d --wait api
```

The API container mounts `data/local/` and checks `/health`. To use Compose PostgreSQL, start `postgres` and set `RETAIL_API_DATABASE_URL` to its connection URI using the service name `postgres`. Use the local server for the examples above when Docker is unavailable.

## Verification and GitHub evidence

```powershell
python -m pytest tests/test_api.py
python -m api.proof
```

The proof command reads the running synthetic API and regenerates the [response JSON](../docs/figures/api/forecast-response.json) and [forecast chart](../docs/figures/api/forecast-response.png). See the [endpoint map](../docs/figures/api/endpoints.md) and [test evidence](../docs/figures/api/test-results.md).
