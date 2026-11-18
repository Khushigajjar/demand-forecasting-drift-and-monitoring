# Demand Forecasting with Drift Monitoring

The daily M5 application starts with a data pipeline that validates and stores sales, calendar events, and prices. The seven-day model and application are later phases.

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
