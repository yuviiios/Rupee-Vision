"""HTTP endpoints.

Routes stay thin: parse and validate, delegate to the ML layer, serialise. All
error translation happens in :mod:`rupeevision.api.errors`.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from http import HTTPStatus
from typing import Any

from flask import Blueprint, current_app, jsonify, request

from rupeevision.api.schemas import PredictRequest
from rupeevision.core.constants import CURRENCY_CODES, MAX_FORECAST_DAYS
from rupeevision.core.exceptions import RupeeVisionError
from rupeevision.core.logging import get_logger
from rupeevision.ml.explain import explain_ridge
from rupeevision.ml.session_models import WINDOW, SessionModels
from rupeevision.ml.forecast_evaluation import record_forecast, scorecard, scored_forecasts

logger = get_logger(__name__)

bp = Blueprint("api", __name__)


def _services() -> Any:
    """Return the service container attached by the app factory."""
    return current_app.extensions["rupeevision"]


@bp.get("/health")
def health() -> tuple[Any, int]:
    """Liveness probe.

    Returns 200 whenever the process is able to serve traffic. Deliberately does
    not touch models or data so that a slow artifact load cannot cause an
    orchestrator to kill an otherwise healthy container.
    """
    return jsonify({"status": "ok"}), HTTPStatus.OK


@bp.get("/ready")
def ready() -> tuple[Any, int]:
    """Readiness probe.

    Verifies that every model artifact can be loaded and that the dataset is not
    stale beyond the configured threshold. Returns 503 when either check fails so
    a load balancer stops routing to this instance.
    """
    services, _ = current_app.extensions["rate_archive"].check(current_app, refresh=False)
    settings = services.settings
    checks: dict[str, Any] = {}
    healthy = True

    try:
        services.registry.warmup()
        checks["models"] = {"status": "ok", "count": len(services.registry.currencies)}
    except RupeeVisionError as exc:
        healthy = False
        checks["models"] = {"status": "error", "reason": exc.message}

    as_of = services.history.as_of
    staleness = (date.today() - as_of).days
    limit = settings.max_data_staleness_days
    data_ok = staleness <= limit
    healthy = healthy and data_ok
    checks["data"] = {
        "status": "ok" if data_ok else "stale",
        "as_of": as_of.isoformat(),
        "age_days": staleness,
        "max_age_days": limit,
    }

    status = HTTPStatus.OK if healthy else HTTPStatus.SERVICE_UNAVAILABLE
    return jsonify({"status": "ready" if healthy else "not_ready", "checks": checks}), status


@bp.get("/currencies")
def currencies() -> tuple[Any, int]:
    """List the supported currencies and the latest observed rate for each."""
    services, _ = current_app.extensions["rate_archive"].check(current_app, refresh=False)
    history = services.history
    payload = [
        {
            "name": name,
            "code": CURRENCY_CODES.get(name, name),
            "latest_rate": round(history.latest(name), 4),
        }
        for name in services.registry.currencies
    ]
    return (
        jsonify(
            {
                "as_of": history.as_of.isoformat(),
                "max_forecast_days": MAX_FORECAST_DAYS,
                "currencies": payload,
            }
        ),
        HTTPStatus.OK,
    )


def _observations(series: Any) -> list[dict[str, object]]:
    """Serialize actual fixing dates and quote values."""
    return [
        {"date": timestamp.date().isoformat(), "rate": float(rate)}
        for timestamp, rate in series.dropna().items()
    ]


@bp.get("/history/<code>")
def rate_history(code: str) -> tuple[Any, int]:
    """Return the active snapshot's observed series for one currency."""
    names = {currency: name for name, currency in CURRENCY_CODES.items()}
    code = code.upper()
    if code not in names:
        return jsonify({"error": "Unsupported currency"}), HTTPStatus.NOT_FOUND
    archive = current_app.extensions["rate_archive"]
    refresh = request.args.get("latest") == "1"
    services, status = archive.check(current_app, refresh=refresh)
    observed = _observations(services.history.frame[names[code]])
    verified_at = archive.last_verified_at
    return jsonify({
        "currency": code,
        "quote_unit": 100 if code == "JPY" else 1,
        "snapshot_sha256": services.snapshot_sha256,
        "as_of": services.history.as_of.isoformat(),
        "last_verified_at": verified_at.isoformat() if verified_at else None,
        "archive_status": status if refresh else None,
        "observations": observed,
    }), HTTPStatus.OK


@bp.get("/performance/live")
def live_performance() -> tuple[Any, int]:
    """Return measured errors for forecasts issued by the app."""
    path = _services().settings.evaluation_db
    if not path.is_file():
        return jsonify({"results": []}), HTTPStatus.OK
    try:
        data = scorecard(path)
    except (OSError, sqlite3.Error):
        logger.exception("forecast_evaluation_read_failed")
        return jsonify({"error": "Live evaluation unavailable"}), HTTPStatus.SERVICE_UNAVAILABLE
    return jsonify({"results": json.loads(data.to_json(orient="records"))}), HTTPStatus.OK


@bp.get("/performance/observations")
def performance_observations() -> tuple[Any, int]:
    """Return scored, first-issued forecasts for monitoring."""
    try:
        frame = scored_forecasts(_services().settings.evaluation_db)
    except (OSError, sqlite3.Error):
        logger.exception("forecast_outcomes_read_failed")
        return jsonify({"error": "Forecast outcomes unavailable"}), HTTPStatus.SERVICE_UNAVAILABLE
    return jsonify({"results": json.loads(frame.to_json(orient="records"))}), HTTPStatus.OK


@bp.get("/models/explain/<code>")
def model_explanation(code: str) -> tuple[Any, int]:
    """Describe the active model's forecast without changing its selection."""
    horizon = request.args.get("horizon", default=7, type=int)
    names = {currency: name for name, currency in CURRENCY_CODES.items()}
    if code not in names or not 1 <= horizon <= MAX_FORECAST_DAYS:
        return jsonify({"error": "Invalid currency or horizon"}), HTTPStatus.BAD_REQUEST
    services, _ = current_app.extensions["rate_archive"].check(current_app, refresh=False)
    registry = services.registry
    if not isinstance(registry, SessionModels):
        return jsonify({"model": "Legacy LSTM", "horizon": horizon}), HTTPStatus.OK
    model = registry.release["selected"][code]
    result = {"model": model, "as_of": services.history.as_of.isoformat(), "horizon": horizon}
    if model.startswith("Ridge"):
        levels = services.history.window(names[code], WINDOW + 1).ravel()
        result.update(explain_ridge(registry.models[code], levels, horizon))
    return jsonify(result), HTTPStatus.OK


@bp.route("/predict", methods=["GET", "POST"])
def predict() -> tuple[Any, int]:
    """Forecast exchange rates for the requested horizon.

    Accepts ``?days=N`` on GET or ``{"days": N}`` as a JSON body on POST.
    ``silent=True`` on the body parse means a missing or non-JSON body yields
    ``None`` and is handled by the schema instead of raising a 400 from Werkzeug
    before validation runs.
    """
    payload = request.get_json(silent=True) if request.method == "POST" else None
    parsed = PredictRequest.from_request(args=request.args, json_body=payload)

    refresh = request.args.get("latest") == "1"
    services, archive_status = current_app.extensions["rate_archive"].check(
        current_app, refresh=refresh
    )
    forecast = services.forecaster.forecast(parsed.days)
    logger.info("prediction_served", horizon_days=parsed.days, as_of=str(forecast.as_of))
    result = forecast.to_payload()
    if request.args.get("history") == "1":
        result["recent_observations"] = {
            code: _observations(services.history.frame[name].dropna().tail(60))
            for name, code in CURRENCY_CODES.items()
            if name in forecast.series
        }
    if services.model_version and services.snapshot_sha256:
        result["model_version"] = services.model_version
        result["snapshot_sha256"] = services.snapshot_sha256
    if services.settings.record_issued_forecasts and services.model_version and services.snapshot_sha256:
        try:
            record_forecast(
                services.settings.evaluation_db, forecast, services.history,
                model_version=services.model_version, snapshot_sha256=services.snapshot_sha256,
            )
        except (OSError, ValueError, sqlite3.Error):
            logger.exception("forecast_evaluation_record_failed")
    release = getattr(services.registry, "release", {})
    if trained_through := release.get("trained_through"):
        result["trained_through"] = trained_through
    if refresh:
        result["archive_status"] = archive_status
    return jsonify(result), HTTPStatus.OK


@bp.get("/sentiment")
def sentiment() -> tuple[Any, int]:
    """Fetch market sentiment for all currencies.

    Returns aggregated sentiment scores from Finnhub news (-1 bearish, +1 bullish).

    Returns:
        {sentiments: [{currency, sentiment_score, data_points, timestamp}, ...]}
        or {error: "..."} if Finnhub unavailable.
    """
    services = _services()
    if not services.sentiment_analyzer:
        return (
            jsonify({"error": "Finnhub API key not configured. Set FINNHUB_API_KEY environment variable."}),
            HTTPStatus.SERVICE_UNAVAILABLE,
        )

    sentiments = services.sentiment_analyzer.get_all_sentiments()
    logger.info("sentiment_served", count=len(sentiments))
    return jsonify({"sentiments": sentiments}), HTTPStatus.OK


@bp.get("/economic-calendar")
def economic_calendar() -> tuple[Any, int]:
    """Fetch upcoming economic events relevant to INR.

    Returns RBI, Fed, ECB events filtered for next 30 days.

    Query params:
        days: Look-ahead window (default 30).

    Returns:
        {events: [{country, event, date, impact, ...}, ...]}
    """
    services = _services()
    if not services.calendar:
        return (
            jsonify({"error": "Finnhub API key not configured."}),
            HTTPStatus.SERVICE_UNAVAILABLE,
        )

    days = request.args.get("days", 30, type=int)
    events = services.calendar.get_upcoming_events(days_ahead=min(days, 365))
    logger.info("calendar_served", event_count=len(events))
    return jsonify({"events": events}), HTTPStatus.OK


@bp.get("/correlation")
def correlation() -> tuple[Any, int]:
    """Fetch cross-asset correlation with INR rates.

    Returns rolling correlation for S&P 500, Gold, Oil.

    Returns:
        {correlations: [{asset, correlation, period_days, timestamp}, ...]}
    """
    services = _services()
    if not services.correlation_analyzer:
        return (
            jsonify({"error": "Finnhub API key not configured."}),
            HTTPStatus.SERVICE_UNAVAILABLE,
        )

    correlations = services.correlation_analyzer.get_all_correlations()
    logger.info("correlation_served", asset_count=len(correlations))
    return jsonify({"correlations": correlations}), HTTPStatus.OK


def register_routes(app: Any) -> None:
    """Register the API blueprint on ``app``."""
    app.register_blueprint(bp)
