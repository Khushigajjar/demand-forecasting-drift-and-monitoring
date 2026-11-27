"""Bridge HTTP requests to the existing forecasting and monitoring pipeline."""

import hashlib
import json
import os
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from functools import lru_cache
from uuid import uuid4

import pandas as pd

from evaluation.daily import metrics
from features.daily import build_origins, load_inputs
from ingestion.store import connect
from models.__main__ import forecast_from_artifact
from monitoring.__main__ import run
from retraining.gate import active_model_path


class Unavailable(Exception):
    pass


class Conflict(Exception):
    pass


class NotFound(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    source: str
    local_db: Path
    database_url: str | None
    artifact: Path | None
    registry: Path | None
    report: Path | None
    state: Path
    forecast_imports: Path | None = None
    monitoring_config: Path = Path("configs/monitoring.toml")
    enable_promotion: bool = False
    cors_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls):
        def path(name):
            value = os.environ.get(name)
            return Path(value) if value else None

        source = os.environ.get("RETAIL_SOURCE", "synthetic")
        local = path("RETAIL_LOCAL_DB")
        return cls(
            source, local or Path(f"data/local/{source}.sqlite"),
            None if local else os.environ.get("DATABASE_URL"),
            path("RETAIL_MODEL_ARTIFACT"), path("RETAIL_MODEL_REGISTRY"), path("RETAIL_MONITORING_REPORT"),
            path("RETAIL_API_STATE") or Path(f"data/local/api/{source}"),
            path("RETAIL_ISSUED_FORECASTS"), enable_promotion=os.environ.get("RETAIL_ENABLE_PROMOTION") == "1",
            cors_origins=tuple(origin.strip() for origin in os.environ.get("RETAIL_CORS_ORIGINS", "").split(",")
                               if origin.strip()),
        )


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


@lru_cache(maxsize=2)
def load_booster(path, version, modified):
    from lightgbm import Booster

    return Booster(model_file=str(path))


class ForecastService:
    def __init__(self, settings):
        self.settings = settings
        self.retraining_lock = Lock()

    def model(self):
        artifact = self.settings.artifact
        registry = self.settings.registry
        try:
            if registry is not None and registry.is_file():
                artifact = active_model_path(registry)
            if artifact is None:
                raise Unavailable("Configure a model artifact or active model registry.")
            manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
            if manifest["source"] != self.settings.source or not (artifact / "lightgbm.txt").is_file():
                raise Unavailable("The active artifact does not match the configured source or model files.")
        except (OSError, ValueError, KeyError) as exc:
            raise Unavailable("The active model artifact is unavailable.") from exc
        return artifact, manifest

    def booster(self, artifact, manifest):
        path = artifact / "lightgbm.txt"
        try:
            return load_booster(path.resolve(), manifest["version"], path.stat().st_mtime_ns)
        except Exception as exc:
            raise Unavailable("The active model could not be loaded.") from exc

    def model_info(self):
        artifact, manifest = self.model()
        self.booster(artifact, manifest)
        summary = artifact / "metrics.csv"
        evaluations = []
        if summary.is_file():
            scores = pd.read_csv(summary)
            evaluations = records(scores.loc[scores["model"].eq(manifest["recommendation_from_validation"])])
        elif "parent_version" in manifest and (artifact.parent / "promotion_metrics.csv").is_file():
            scores = pd.read_csv(artifact.parent / "promotion_metrics.csv")
            evaluations = records(scores.loc[scores["policy"].eq("candidate")])
        return {
            **manifest, "model": manifest["recommendation_from_validation"],
            "model_type": manifest["recommendation_from_validation"], "artifact_available": True,
            "evaluation_metrics": evaluations,
        }

    def inputs(self):
        try:
            scope, frames = load_inputs(self.settings.local_db, self.settings.database_url)
            if scope["source"] != self.settings.source:
                raise Unavailable("The ingestion source does not match this API.")
            panel, calendar = build_origins(frames)
        except (ValueError, OSError) as exc:
            raise Unavailable("The ingestion data is unavailable or incomplete.") from exc
        return panel, calendar, scope

    def check_data(self, manifest):
        settings = self.settings
        if not settings.database_url and not settings.local_db.is_file():
            raise Unavailable("The ingestion database is unavailable.")
        with connect(settings.local_db, settings.database_url) as (connection, _):
            cursor = connection.cursor()
            cursor.execute("SELECT scope FROM dataset_scope WHERE id = 1")
            row = cursor.fetchone()
            if row is None or json.loads(row[0]) != manifest["scope"]:
                raise Unavailable("The active artifact and ingestion scopes differ.")
            cursor.execute("SELECT 1 FROM sales LIMIT 1")
            if cursor.fetchone() is None:
                raise Unavailable("There are no ingested sales.")

    def forecast(self, as_of, store_id, item_id):
        artifact, manifest = self.model()
        panel, calendar, scope = self.inputs()
        if manifest["scope"] != scope:
            raise Unavailable("The active artifact and ingestion scopes differ.")
        latest = panel["date"].max()
        origin = pd.Timestamp(as_of) if as_of else latest
        if origin < pd.Timestamp(manifest["train_through"]) or not panel["date"].eq(origin).any():
            raise Conflict("Forecast origin must be an observed date on or after model training.")
        if not set(pd.date_range(origin + pd.Timedelta(days=1), periods=7)).issubset(calendar["date"]):
            raise Conflict("The calendar must cover all seven forecast dates.")
        if (store_id or item_id) and not any(
            (store_id is None or store == store_id) and (item_id is None or item == item_id)
            for store, item in scope["series"]
        ):
            raise NotFound("No matching product/store series.")

        # Only forecasts issued at the latest observed origin enter monitoring history.
        if origin == latest:
            directory = self.settings.state / "issued"
            key = hashlib.sha256(f'{manifest["version"]}:{origin.date()}'.encode()).hexdigest()
            issuance = directory / f"{key}.csv"
            if not issuance.exists():
                initial = artifact / "forecasts.csv"
                if origin == pd.Timestamp(manifest["train_through"]) and initial.is_file():
                    forecasts = pd.read_csv(initial)
                else:
                    forecasts = forecast_from_artifact(
                        panel, calendar, scope, artifact, origin, booster=self.booster(artifact, manifest),
                    )
                forecasts = forecasts.assign(issued_policy=manifest["recommendation_from_validation"])
                directory.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=directory) as temporary:
                    staged = Path(temporary) / "issuance.csv"
                    forecasts.to_csv(staged, index=False)
                    try:
                        os.link(staged, issuance)
                    except FileExistsError:
                        pass
            forecasts = pd.read_csv(issuance, parse_dates=["origin", "date"])
            generated = datetime.fromtimestamp(issuance.stat().st_mtime, UTC)
        else:
            forecasts = forecast_from_artifact(
                panel, calendar, scope, artifact, origin, booster=self.booster(artifact, manifest),
            )
            generated = datetime.now(UTC)

        return self.format_forecasts(forecasts, manifest["recommendation_from_validation"], store_id, item_id,
                                     generated, bool(origin == latest))

    @staticmethod
    def format_forecasts(forecasts, policy, store_id, item_id, generated, archived):
        selected = forecasts.loc[forecasts["model"].eq(policy)]
        if store_id is not None:
            selected = selected.loc[selected["store_id"].eq(store_id)]
        if item_id is not None:
            selected = selected.loc[selected["item_id"].eq(item_id)]
        if selected.empty:
            raise NotFound("No matching saved forecast.")
        first = selected.iloc[0]
        selected = selected.assign(date=selected["date"].dt.strftime("%Y-%m-%d"))
        selected = selected.assign(predicted_sales=selected["prediction"])
        return {
            "source": first["source"], "model_version": first["model_version"],
            "model": policy, "origin": first["origin"].date(), "horizon": 7, "generated_at": generated,
            "archived": archived, "store_id": store_id, "item_id": item_id,
            "forecasts": records(selected[["store_id", "item_id", "date", "horizon",
                                           "prediction", "predicted_sales", "method"]]),
        }

    def saved_forecast(self, store_id, item_id):
        paths = list((self.settings.state / "issued").glob("*.csv"))
        try:
            artifact, manifest = self.model()
        except Unavailable:
            manifest = {}
        else:
            if (artifact / "forecasts.csv").is_file():
                paths.append(artifact / "forecasts.csv")
        newest = None
        for path in paths:
            frame = pd.read_csv(path, parse_dates=["origin", "date"])
            rows = frame.loc[frame["store_id"].eq(store_id) & frame["item_id"].eq(item_id)
                             & frame["source"].eq(self.settings.source)]
            if rows.empty:
                continue
            first = rows.iloc[0]
            policy = first.get("issued_policy")
            if not policy and first["model_version"] == manifest.get("version"):
                policy = manifest["recommendation_from_validation"]
            if not policy:
                continue
            generated = datetime.fromtimestamp(path.stat().st_mtime, UTC)
            ordering = (first["origin"], generated)
            if newest is None or ordering > newest[0]:
                newest = ordering, rows, policy, generated
        if newest is None:
            raise NotFound("No saved forecast for this product and store.")
        _, rows, policy, generated = newest
        return self.format_forecasts(rows, policy, store_id, item_id, generated, True)

    def report(self, filename, start=None, end=None, store_id=None, item_id=None):
        runs = self.settings.state / "runs"
        completed = sorted(runs.glob("*/.complete"), reverse=True)
        folder = completed[0].parent if completed else self.settings.report
        if folder is None or not (folder / filename).is_file():
            raise NotFound("No monitoring report is available.")
        try:
            context = pd.read_csv(folder / "forecast_actuals.csv", nrows=1)
            row = context.iloc[0]
            if row["source"] != self.settings.source:
                raise Unavailable("Monitoring report source does not match the configured source.")
            report = {
                "source": row["source"], "model_version": row["model_version"],
                "reported_at": datetime.fromtimestamp((folder / filename).stat().st_mtime, UTC),
                "observations": records(pd.read_csv(folder / filename)),
            }
            if filename == "feature_drift.csv":
                dataset = report["observations"]
                statuses = {item.get("status") for item in dataset}
                report.update(
                    drift_status="drift" if "drift" in statuses else "stable" if "stable" in statuses else "insufficient_data",
                    features=[item["feature"] for item in dataset],
                    reference_dataset={"nonmissing_by_feature": {
                        item["feature"]: item.get("reference_count") for item in dataset
                    }},
                    current_dataset={"nonmissing_by_feature": {
                        item["feature"]: item.get("current_count") for item in dataset
                    }, "as_of": dataset[0].get("as_of") if dataset else None},
                    evidently_summary_available=(folder / "evidently.html").is_file(),
                )
            else:
                report.update(self.performance_summary(folder, start, end, store_id, item_id))
                if any((start, end, store_id, item_id)):
                    report["observations"] = []
            return report
        except (OSError, ValueError, KeyError, IndexError) as exc:
            raise Unavailable("Monitoring report is incomplete.") from exc

    @staticmethod
    def performance_summary(folder, start, end, store_id, item_id):
        rows = pd.read_csv(folder / "forecast_actuals.csv", parse_dates=["date"])
        for column, value in (("store_id", store_id), ("item_id", item_id)):
            if value is not None:
                rows = rows.loc[rows[column].eq(value)]
        if start:
            rows = rows.loc[rows["date"].ge(pd.Timestamp(start))]
        if end:
            rows = rows.loc[rows["date"].le(pd.Timestamp(end))]
        actual = rows.dropna(subset=["actual"])
        scores = records(metrics(actual.assign(group="selected"), ["group"]).drop(columns="group")) if not actual.empty else []
        return {
            "summary": scores[0] if scores else None,
            "evaluation_period": {
                "start_date": str(actual["date"].min().date()) if not actual.empty else None,
                "end_date": str(actual["date"].max().date()) if not actual.empty else None,
            },
            "matched_observations": len(actual),
            "status": "available" if scores else "awaiting_actuals" if not rows.empty else "no_matching_forecasts",
        }

    def retrain(self):
        if not self.retraining_lock.acquire(blocking=False):
            raise Conflict("A retraining evaluation is already running.")
        try:
            if self.settings.enable_promotion and self.settings.registry is None:
                raise Unavailable("Promotion requires a configured model registry.")
            artifact, manifest = self.model()
            panel, calendar, scope = self.inputs()
            if manifest["scope"] != scope:
                raise Unavailable("The active artifact and ingestion scopes differ.")
            paths = sorted((self.settings.state / "issued").glob("*.csv"))
            if self.settings.forecast_imports is not None:
                paths.extend(sorted(self.settings.forecast_imports.glob("*.csv")))
            original = artifact / "forecasts.csv"
            if original.is_file():
                paths.append(original)
            batches = []
            for path in paths:
                forecasts = pd.read_csv(path, parse_dates=["origin", "date"])
                selected = forecasts.loc[
                    forecasts["model_version"].eq(manifest["version"])
                    & forecasts["source"].eq(scope["source"])
                ]
                if not selected.empty:
                    batches.append(selected)
            if not batches:
                raise Conflict("Issue or import forecasts for the active model before requesting retraining.")
            as_of = panel["date"].max()
            if as_of <= pd.Timestamp(manifest["train_through"]):
                raise Conflict("Ingest post-training observations before requesting retraining.")
            with self.settings.monitoring_config.open("rb") as source:
                config = tomllib.load(source)
            run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"
            output = self.settings.state / "runs" / run_id
            registry = self.settings.registry if self.settings.enable_promotion else None
            _, decision = run(panel, calendar, scope, artifact, pd.concat(batches),
                              as_of, config, output, registry)
            (output / ".complete").touch()
            return {"run_id": run_id, "model_version": manifest["version"], "decision": decision}
        finally:
            self.retraining_lock.release()
