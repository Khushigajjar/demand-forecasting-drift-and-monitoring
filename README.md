# Demand Forecasting with Drift Monitoring

The daily M5 pipeline validates and stores sales, calendar events, and prices, then compares two models that forecast seven days of unit sales per product and store.

## Run the M5 data pipeline

Python 3.11 or newer is required. To try the pipeline without downloading data, run:

```powershell
python -m ingestion --source synthetic
```

The command prints an ingestion report and stores the labeled fixture in `data/local/synthetic.sqlite`. For real data, put the files listed in the [data dictionary](data/README.md) under `data/raw/m5/`, then run:

```powershell
python -m ingestion
python -m ingestion --start 2016-04-01 --end 2016-04-30
```

These commands use `data/local/m5.sqlite`. The second command illustrates a date-bounded refresh. Rerunning a batch upserts the same business keys and adds a separate audit entry. Use `--config` to select another scope and `--local-db` to choose a database file.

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

With M5 data ingested, run `python -m models train`. If `DATABASE_URL` is set, both commands read PostgreSQL. To use a local file explicitly, pass `--local-db PATH` before `train` or `forecast`.

Training prints measured validation and test metrics and saves a versioned model bundle under `data/local/model_runs/`. Use the path printed by training to generate forecasts from that bundle again.

```powershell
python -m models --source synthetic forecast --artifact data/local/model_runs/YOUR_RUN_ID --output data/local/next7.csv
```

See the [evaluation protocol](evaluation/README.md) for feature availability, validation windows, sparse demand handling, and output definitions.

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
