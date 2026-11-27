# Demand Forecasting with Drift Monitoring

The daily forecasting demo generates and stores synthetic sales, calendar rows, and prices, then compares two models that forecast seven days of sales per product and store.

## Generate and load synthetic data

From the project root with Python 3.11 or newer:

```powershell
python -m ingestion --source synthetic
```

The command stores the fixture in `data/local/synthetic.sqlite` and prints an ingestion report. To refresh a date range, run:

```powershell
python -m ingestion --start 2024-01-01 --end 2024-01-31
```

Rerunning a batch upserts the same keys and adds an audit entry. Use `--config` to choose another product scope and `--local-db` to choose a database file. See the [data dictionary](data/README.md) for the stored tables.

### PostgreSQL

Copy `.env.example` to `.env`, set a local development password, and use the same password in the connection string below. URL-encode it if it contains reserved URI characters.

```powershell
python -m pip install -r requirements.txt
docker compose up -d --wait postgres
$env:DATABASE_URL = "postgresql://retail:YOUR_PASSWORD@localhost:5432/retail"
python -m ingestion
```

Use a separate database for synthetic data. Run the ingestion tests with `python -m pytest`.

## Train and evaluate seven-day forecasts

```powershell
python -m pip install -r requirements.txt
python -m ingestion --source synthetic
python -m models --source synthetic train
```

If `DATABASE_URL` is set, the commands use PostgreSQL. To use a local file explicitly, pass `--local-db PATH` before `train` or `forecast`.

Training prints measured validation and test metrics and saves a versioned model bundle under `data/local/model_runs/`. Use the path printed by training to generate forecasts from that bundle again.

```powershell
python -m models --source synthetic forecast --artifact data/local/model_runs/YOUR_RUN_ID --output data/local/next7.csv
```

See the [evaluation protocol](evaluation/README.md) for feature availability, validation windows, sparse demand handling, and output definitions.

## Monitor forecasts and validate retraining

```powershell
python -m monitoring.demo --figures docs/figures
```

The synthetic replay introduces a controlled shift in price and sales. It generates separate feature drift and forecast error reports, then compares a retrained candidate with the incumbent on forward validation weeks. See the [monitoring guide](monitoring/README.md) for real-data commands, thresholds, and model promotion.

In the synthetic replay, the second consecutive breach triggered retraining. On the next two weeks of validation, WAPE fell from **52.12% to 11.70%** and signed bias moved from **−52.12% to −2.40%**. The candidate passed both promotion criteria.

![Synthetic replay showing six feature drift signals and weekly WAPE against the alert threshold](docs/figures/monitoring.png)

![Synthetic forward validation comparing incumbent and candidate WAPE and signed bias](docs/figures/promotion.png)

## Serve forecasts with FastAPI

Follow the [API setup and endpoint table](api/README.md) to run the local service, try the documented requests, and queue candidate evaluation through the existing promotion gate. The [architecture diagram](docs/figures/api/architecture.md), [endpoint map](docs/figures/api/endpoints.md), and [test results](docs/figures/api/test-results.md) show how the service fits into the pipeline.

![Seven-day synthetic API forecast for CA_1 and SYNTH_01, with model version and predicted units](docs/figures/api/forecast-response.png)

## Earlier weekly replay

```powershell
python weekly_demand.py
```

The script uses only the Python standard library. Results are written to `weekly_results/`.

### Weekly replay in Docker

```powershell
docker build -t weekly-demand .
docker run --rm --mount "type=bind,source=${PWD},target=/output" weekly-demand --output /output/weekly_results
```

See [Weekly retail demand and inventory replay](WEEKLY_ANALYSIS.md) for the methodology, results, output files, and data attribution.
