"""FastAPI entry point for the retail forecasting service."""

import logging
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Annotated, Any, Literal
from time import perf_counter

from fastapi import BackgroundTasks, FastAPI, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from api.service import Conflict, ForecastService, NotFound, Settings, Unavailable
from api.jobs import Jobs


logger = logging.getLogger(__name__)
API_VERSION = "1.1"
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
Store = Annotated[str, Field(min_length=1, max_length=80, pattern=ID_PATTERN)]
Item = Annotated[str, Field(min_length=1, max_length=100, pattern=ID_PATTERN)]


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "examples": [{"store_id": "CA_1", "item_id": "FOODS_1_001", "horizon": 7}],
    })

    store_id: Store | None = None
    item_id: Item | None = None
    as_of: date | None = Field(default=None, description="Observed forecast origin. Defaults to latest.")
    horizon: Literal[7] = 7


class ForecastDay(BaseModel):
    store_id: str
    item_id: str
    date: date
    horizon: int = Field(ge=1, le=7)
    prediction: float = Field(ge=0)
    predicted_sales: float = Field(ge=0)
    method: str


class ForecastResponse(BaseModel):
    source: str
    model_version: str
    model: str
    origin: date
    archived: bool
    forecasts: list[ForecastDay]
    horizon: Literal[7]
    generated_at: datetime
    store_id: str | None = None
    item_id: str | None = None


class CurrentModel(BaseModel):
    source: str
    version: str
    model: str
    train_through: date
    created_at: datetime
    parent_version: str | None = None
    model_type: str
    artifact_available: bool
    evaluation_metrics: list[dict[str, Any]]


class MonitoringResponse(BaseModel):
    source: str
    model_version: str
    observations: list[dict[str, Any]]
    reported_at: datetime


class DriftResponse(MonitoringResponse):
    drift_status: str
    features: list[str]
    reference_dataset: dict[str, Any]
    current_dataset: dict[str, Any]
    evidently_summary_available: bool


class PerformanceResponse(MonitoringResponse):
    summary: dict[str, Any] | None
    evaluation_period: dict[str, str | None]
    matched_observations: int
    status: str


class RetrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    reason: str = Field(default="Manual API request", min_length=1, max_length=300)


class RetrainingResponse(BaseModel):
    job_id: str
    status: str
    reason: str
    requested_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    result: dict[str, Any] | None


class ErrorResponse(BaseModel):
    detail: str


def create_app(settings: Settings | None = None) -> FastAPI:
    service = ForecastService(settings or Settings.from_env())
    jobs = Jobs(service.settings.state / "jobs.sqlite")

    @asynccontextmanager
    async def lifespan(_):
        jobs.recover()
        yield

    app = FastAPI(
        title="Retail Demand Forecasting API", version=API_VERSION, lifespan=lifespan,
        description="Seven-day product/store forecasts, drift and error reports, and guarded candidate evaluation.",
        responses={503: {"model": ErrorResponse, "description": "Required pipeline data is unavailable."}},
    )
    if service.settings.cors_origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=list(service.settings.cors_origins),
            allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
        )

    @app.middleware("http")
    async def log_request(request, call_next):
        started = perf_counter()
        response = await call_next(request)
        logger.info("http_request method=%s route=%s status=%d duration_ms=%.1f",
                    request.method, request.scope.get("route").path if request.scope.get("route") else "unmatched",
                    response.status_code, (perf_counter() - started) * 1000)
        return response

    @app.exception_handler(Unavailable)
    async def unavailable(_, exc):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Conflict)
    async def conflict(_, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(NotFound)
    async def not_found(_, exc):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected_error(_, exc):
        logger.error("Pipeline request failed", exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "The pipeline could not complete the request."})

    @app.get("/health", summary="Check model and ingestion readiness")
    def health():
        artifact_available = model_loaded = data_available = False
        try:
            artifact, manifest = service.model()
            artifact_available = True
            service.booster(artifact, manifest)
            model_loaded = True
            service.check_data(manifest)
            data_available = True
        except Exception:
            logger.exception("readiness_check_failed")
        ready = model_loaded and data_available
        return JSONResponse(status_code=200 if ready else 503, content={
            "status": "ok" if ready else "unavailable", "source": service.settings.source,
            "api_version": API_VERSION, "model_loaded": model_loaded,
            "artifact_paths_accessible": artifact_available, "data_available": data_available,
        })

    @app.post("/forecast", summary="Generate seven-day forecasts", responses={
        404: {"model": ErrorResponse, "description": "The product/store filter matched no series."},
        409: {"model": ErrorResponse, "description": "The requested forecast origin is ineligible."},
    })
    def forecast(request: ForecastRequest) -> ForecastResponse:
        """Generate forecasts with the selected active policy. The latest observed origin is archived."""
        return ForecastResponse(**service.forecast(request.as_of, request.store_id, request.item_id))

    @app.get("/forecast/{store_id}/{item_id}", summary="Retrieve the latest saved forecast", responses={
        404: {"model": ErrorResponse, "description": "No saved forecast for this series."},
    })
    def saved_forecast(
        store_id: Annotated[str, Path(min_length=1, max_length=80, pattern=ID_PATTERN)],
        item_id: Annotated[str, Path(min_length=1, max_length=100, pattern=ID_PATTERN)],
    ) -> ForecastResponse:
        return ForecastResponse(**service.saved_forecast(store_id, item_id))

    @app.get("/models/current", summary="Get the active model")
    def current_model() -> CurrentModel:
        return CurrentModel(**service.model_info())

    missing_report = {404: {"model": ErrorResponse, "description": "No report snapshot is available."}}

    @app.get("/monitoring/drift", summary="Get feature drift results", responses=missing_report)
    def drift() -> DriftResponse:
        return DriftResponse(**service.report("feature_drift.csv"))

    @app.get("/monitoring/performance", summary="Get forecast error results", response_model=PerformanceResponse, responses={
        **missing_report, 400: {"model": ErrorResponse, "description": "The date range is reversed."},
    })
    def performance(
        start_date: date | None = None, end_date: date | None = None,
        store_id: Annotated[str | None, Query(max_length=80, pattern=ID_PATTERN)] = None,
        item_id: Annotated[str | None, Query(max_length=100, pattern=ID_PATTERN)] = None,
    ):
        if start_date and end_date and start_date > end_date:
            return JSONResponse(status_code=400, content={"detail": "start_date must be on or before end_date."})
        return PerformanceResponse(**service.report("performance.csv", start_date, end_date, store_id, item_id))

    def evaluate_job(job_id):
        jobs.start(job_id)
        try:
            result = service.retrain()
        except (Conflict, Unavailable) as exc:
            logger.info("retraining_blocked job_id=%s reason=%s", job_id, exc)
            jobs.finish(job_id, "blocked", {"detail": str(exc)})
        except Exception:
            logger.exception("retraining_failed job_id=%s", job_id)
            jobs.finish(job_id, "failed", {"detail": "Candidate evaluation failed. See the server log."})
        else:
            jobs.finish(job_id, "completed", result)

    @app.post("/retraining/trigger", status_code=202, summary="Queue candidate evaluation", responses={
        409: {"model": ErrorResponse, "description": "An evaluation is already queued or running."},
    })
    def retrain(tasks: BackgroundTasks, request: RetrainingRequest | None = None) -> RetrainingResponse:
        service.model()
        job = jobs.enqueue((request or RetrainingRequest()).reason)
        if job is None:
            raise Conflict("A retraining evaluation is already queued or running.")
        logger.info("retraining_queued job_id=%s", job["job_id"])
        tasks.add_task(evaluate_job, job["job_id"])
        return RetrainingResponse(**job)

    @app.get("/retraining/status/{job_id}", summary="Get candidate evaluation status", responses={
        404: {"model": ErrorResponse, "description": "Unknown job ID."},
    })
    def retraining_status(job_id: Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]) -> RetrainingResponse:
        job = jobs.get(job_id)
        if job is None:
            raise NotFound("Unknown retraining job.")
        return RetrainingResponse(**job)

    return app


app = create_app()
