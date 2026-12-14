"""Schema shared by the AtmosIQ publisher and dashboard reader."""

import hashlib
import json
from datetime import timedelta
from math import isfinite

from atmosiq.time import timestamp, utc_hour

VERSION = 1
LIMIT = 2_000_000
UNITS = {
    "us_aqi": "US AQI",
    "temperature_2m": "°C",
    "precipitation": "mm",
    "rain_probability": "probability",
    "relative_humidity_2m": "%",
    "uv_index": "index",
    "wind_speed_10m": "km/h",
    "wind_direction_10m": "°",
}
STATUSES = {"ok", "fallback", "undefined", "unavailable", "stale", "failed"}
HEALTH = {"healthy", "degraded", "unavailable"}
STATES = {"pending", "incomplete", "failed", "completed"}
KINDS = {"agent", "alert", "report", "llm_call", "drift", "notification", "retraining"}


def canonical(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def envelope(content):
    validate(content)
    return {"schema_version": VERSION, "sha256": digest(content), "content": content}


def load(data):
    if len(data) > LIMIT:
        raise ValueError("public snapshot exceeds the size limit")
    value = json.loads(data)
    if value["schema_version"] != VERSION or digest(value["content"]) != value["sha256"]:
        raise ValueError("invalid public snapshot version or checksum")
    validate(value["content"])
    return value["content"]


def validate(content):
    generated = timestamp(content["generated_at"])
    if content["mode"] not in ("live", "demo"):
        raise ValueError("invalid source mode")
    issue = content["issue"]
    if issue is None and content["forecasts"]:
        raise ValueError("forecast rows require an issue")
    keys = set()
    if issue is not None:
        origin, cutoff = timestamp(issue["issue_time"]), timestamp(issue["cutoff"])
        if (
            issue["location"] != "lahore"
            or origin != utc_hour(origin)
            or origin != utc_hour(cutoff)
            or cutoff > generated
            or issue["state"] not in STATES
            or issue["health"] not in HEALTH
            or not issue["portfolio_version"]
        ):
            raise ValueError("invalid issue metadata")
        for row in content["forecasts"]:
            output, horizon, value, status = (
                row[k] for k in ("output", "horizon", "value", "status")
            )
            key = output, horizon
            if (
                output not in UNITS
                or row["unit"] != UNITS[output]
                or type(horizon) is not int
                or not 1 <= horizon <= 24
                or key in keys
                or status not in STATUSES
                or timestamp(row["valid_time"]) != origin + timedelta(hours=horizon)
                or (status in ("ok", "fallback")) != finite(value)
                or value is not None
                and not finite(value)
                or not row["model"]
                or not row["model_version"]
            ):
                raise ValueError("invalid forecast row")
            keys.add(key)
        if issue["state"] == "completed" and (
            len(keys) != 192
            or any(
                row["status"] not in {"ok", "fallback", "undefined"} for row in content["forecasts"]
            )
            or issue["health"] == "unavailable"
        ):
            raise ValueError("completed issue has invalid coverage")
        if issue["state"] != "completed" and issue["health"] != "unavailable":
            raise ValueError("incomplete issue cannot be healthy")
        if issue["health"] == "healthy" and any(
            row["status"] == "fallback" for row in content["forecasts"]
        ):
            raise ValueError("provider fallback cannot be healthy")
    for row in content["current"]:
        if (
            row["output"] not in UNITS
            or row["unit"] != UNITS[row["output"]]
            or not finite(row["value"])
            or timestamp(row["acquired_at"]) > generated
            or row["record_type"] not in ("observation", "modeled_estimate", "provider_forecast")
            or not row["source"]
        ):
            raise ValueError("invalid current condition")
        timestamp(row["valid_time"])
    identities = set()
    if len(content["activity"]) > 250:
        raise ValueError("public activity exceeds the row limit")
    for activity in content["activity"]:
        if (
            activity["kind"] not in KINDS
            or not activity["event_id"]
            or not activity["run_id"]
            or activity["event_id"] in identities
            or not isinstance(activity["record"], dict)
        ):
            raise ValueError("invalid activity record")
        identities.add(activity["event_id"])
        timestamp(activity["issue"])
        timestamp(activity["recorded_at"])
