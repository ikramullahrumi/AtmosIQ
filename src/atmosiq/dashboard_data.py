"""Bounded loading and clearly labeled fixtures for the intelligence dashboard."""

import logging
import os
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from time import monotonic

from atmosiq.publication import LIMIT, UNITS, load, validate
from atmosiq.snapshot_transport import read_https
from atmosiq.time import timestamp

DEFAULT_CACHE_SECONDS = 30
REFRESH_COOLDOWN = 1
CLOCK_SKEW = timedelta(minutes=5)
LOGGER = logging.getLogger(__name__)
LABELS = {
    "us_aqi": "US AQI",
    "temperature_2m": "Temperature",
    "precipitation": "Precipitation",
    "rain_probability": "Rain probability",
    "relative_humidity_2m": "Humidity",
    "uv_index": "UV index",
    "wind_speed_10m": "Wind speed",
    "wind_direction_10m": "Wind direction",
}


def read_bounded(path, limit):
    with Path(path).open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError("file exceeds the size limit")
    return data


def live_snapshot(source=None):
    if source is None:
        source = os.getenv("ATMOSIQ_SNAPSHOT", "")
    if not source:
        raise FileNotFoundError("snapshot source is not configured")
    if source.startswith("https://"):
        data = read_https(source)
    else:
        data = read_bounded(source, LIMIT)
    content = load(data)
    if content["mode"] != "live":
        raise ValueError("live source supplied a demonstration snapshot")
    latest = datetime.now(UTC) + CLOCK_SKEW
    if timestamp(content["generated_at"]) > latest or any(
        timestamp(event["recorded_at"]) > latest for event in content["activity"]
    ):
        raise ValueError("future publication or activity")
    return content


def cache_lifetime():
    try:
        seconds = int(os.getenv("ATMOSIQ_SNAPSHOT_CACHE_SECONDS", DEFAULT_CACHE_SECONDS))
    except ValueError:
        return DEFAULT_CACHE_SECONDS
    return max(1, min(300, seconds))


@dataclass(frozen=True)
class SnapshotReading:
    content: dict | None
    attempted_at: datetime
    last_success_at: datetime | None
    retrieved_at: datetime | None
    cached: bool = False
    error: str | None = None
    incomplete_issue: str | None = None
    incomplete_count: int | None = None


class SnapshotReader:
    """Keep one verified complete publication and coalesce hosted requests."""

    def __init__(self, source, lifetime, *, loader=live_snapshot, clock=monotonic):
        self.source = source
        self.lifetime = lifetime
        self.loader = loader
        self.clock = clock
        self.lock = Lock()
        self.finished = None
        self.result = None
        self.complete = None
        self.complete_at = None
        self.last_success = None

    def read(self, *, refresh=False):
        requested = self.clock()
        with self.lock:
            if self.finished is not None and self.source.startswith("https://"):
                interval = REFRESH_COOLDOWN if refresh else self.lifetime
                if requested - self.finished < interval:
                    return replace(self.result, cached=self.result.content is not None)
            attempted = datetime.now(UTC)
            try:
                content = self.loader(self.source)
            except TimeoutError:
                result = self.failure(attempted, "deadline")
            except OSError:
                result = self.failure(attempted, "unreachable")
            except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
                result = self.failure(attempted, "invalid")
            else:
                result = self.accept(content, attempted)
            self.finished = self.clock()
            self.result = result
            return result

    def failure(self, attempted, error):
        LOGGER.warning("Live snapshot refresh failed (%s)", error)
        return SnapshotReading(
            self.complete,
            attempted,
            self.last_success,
            self.complete_at,
            cached=self.complete is not None,
            error=error,
        )

    def accept(self, content, attempted):
        retrieved = datetime.now(UTC)
        self.last_success = retrieved
        issue = content["issue"]
        if issue and issue["state"] == "completed":
            self.complete, self.complete_at = content, retrieved
            return SnapshotReading(content, attempted, retrieved, retrieved)
        if self.complete is None and issue:
            return SnapshotReading(content, attempted, retrieved, retrieved)
        available = sum(row["value"] is not None for row in content["forecasts"])
        return SnapshotReading(
            self.complete,
            attempted,
            retrieved,
            self.complete_at,
            cached=self.complete is not None,
            incomplete_issue=issue["issue_time"] if issue else None,
            incomplete_count=available,
        )


def demo_snapshot():
    now = datetime.now(UTC)
    origin = now.replace(minute=0, second=0, microsecond=0)
    metrics = {
        "us_aqi": 128.0,
        "temperature_2m": 19.4,
        "precipitation": 0.0,
        "rain_probability": 0.11,
        "relative_humidity_2m": 62.0,
        "uv_index": 1.0,
        "wind_speed_10m": 11.5,
        "wind_direction_10m": 310.0,
    }
    shifts = (8.0, 3.5, 0.15, 0.08, -5.0, 3.0, 4.0, 60.0)
    from math import sin

    forecasts = []
    for (output, base), shift in zip(metrics.items(), shifts, strict=True):
        fallback = output in {"us_aqi", "rain_probability"}
        for horizon in range(1, 25):
            phase = sin(horizon / 24 * 6.283)
            value = base + shift * phase
            value = value % 360 if output == "wind_direction_10m" else max(0.0, value)
            forecasts.append(
                {
                    "output": output,
                    "horizon": horizon,
                    "value": round(value, 2),
                    "unit": UNITS[output],
                    "valid_time": (origin + timedelta(hours=horizon)).isoformat(),
                    "issue_time": origin.isoformat(),
                    "method": "illustration",
                    "status": "fallback" if fallback else "ok",
                    "model": "illustrative provider" if fallback else "illustrative portfolio",
                    "model_version": "demo-v1",
                    "provenance": ["synthetic illustration"],
                    "fallback_reason": "illustrative missing model input" if fallback else None,
                }
            )
    current = [
        {
            "output": key,
            "value": value,
            "unit": UNITS[key],
            "valid_time": origin.isoformat(),
            "acquired_at": origin.isoformat(),
            "available_at": origin.isoformat(),
            "source": "synthetic illustration",
            "record_type": "modeled_estimate" if key == "us_aqi" else "provider_forecast",
        }
        for key, value in metrics.items()
    ]
    records = (
        (
            "agent",
            "forecast",
            {
                "agent": "forecast",
                "status": "completed",
                "health": "degraded",
                "expected_keys": 192,
                "actual_keys": 192,
                "duration_ms": 780,
            },
        ),
        ("agent", "alert", {"agent": "alert", "status": "completed", "duration_ms": 75}),
        (
            "agent",
            "drift",
            {"agent": "drift", "status": "insufficient_evidence", "duration_ms": 40},
        ),
        ("agent", "report", {"agent": "report", "status": "completed", "duration_ms": 100}),
        (
            "alert",
            "aqi-alert",
            {
                "title": "Illustrative air-quality advisory",
                "alert_id": "demo-aqi",
                "category": "air_quality",
                "severity": 1,
                "transition": "opened",
                "thresholds": [101],
                "threshold_source": "https://www.airnow.gov/aqi/aqi-basics/",
                "unit": "US AQI",
                "triggers": [forecasts[0]],
                "limitations": ["Synthetic indication"],
                "guidance": {
                    "general_public": "Check source conditions before planning outdoor activity.",
                    "sensitive_groups": "Review the advisory and your established care guidance.",
                    "outdoor_workers": "Check local air quality before extended outdoor work.",
                },
            },
        ),
        (
            "report",
            "daily",
            {
                "title": "Illustrative daily report",
                "trigger": "daily",
                "forecast_ref": "demo-forecast",
                "alert_refs": ["aqi-alert"],
                "health": "degraded",
                "text": "This synthetic issue demonstrates coverage and provider fallback labels.",
            },
        ),
        (
            "llm_call",
            "wording",
            {
                "agent": "report",
                "status": "failed",
                "failure": "timeout",
                "latency_ms": 5000,
                "attempt": 1,
            },
        ),
        (
            "drift",
            "evidence",
            {
                "metric": "temperature_2m",
                "type": "data",
                "status": "insufficient_evidence",
                "threshold": 0.3,
                "score": None,
                "sample_count": 8,
                "reference": "demo-reference",
            },
        ),
    )
    content = {
        "mode": "demo",
        "generated_at": now.isoformat(),
        "current": current,
        "issue": {
            "location": "lahore",
            "issue_time": origin.isoformat(),
            "cutoff": origin.isoformat(),
            "portfolio_version": "demo-v1",
            "state": "completed",
            "health": "degraded",
        },
        "forecasts": forecasts,
        "activity": [
            {
                "kind": kind,
                "event_id": key,
                "run_id": "demo",
                "location": "lahore",
                "recorded_at": origin.isoformat(),
                "issue": origin.isoformat(),
                "record": record,
            }
            for kind, key, record in records
        ],
    }
    validate(content)
    return content
