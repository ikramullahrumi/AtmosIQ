"""Bounded loading and clearly labeled fixtures for the intelligence dashboard."""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from atmosiq.publication import LIMIT, UNITS, load, validate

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


def live_snapshot():
    source = os.getenv("ATMOSIQ_SNAPSHOT", "")
    if not source:
        raise FileNotFoundError("snapshot source is not configured")
    if source.startswith("https://"):
        location = urlsplit(source)
        if not location.hostname or location.username or location.password:
            raise ValueError("invalid snapshot location")
        with urlopen(source, timeout=5) as response:
            if urlsplit(response.geturl()).scheme != "https":
                raise ValueError("snapshot requires HTTPS")
            data = response.read(LIMIT + 1)
    else:
        data = read_bounded(source, LIMIT)
    content = load(data)
    if content["mode"] != "live":
        raise ValueError("live source supplied a demonstration snapshot")
    return content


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
                "recorded_at": origin.isoformat(),
                "issue": origin.isoformat(),
                "record": record,
            }
            for kind, key, record in records
        ],
    }
    validate(content)
    return content
