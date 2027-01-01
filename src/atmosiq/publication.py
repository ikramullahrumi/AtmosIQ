"""Schema shared by the AtmosIQ publisher and dashboard reader."""

import hashlib
import json
import re
from datetime import timedelta
from math import isfinite

from atmosiq.domain import FIELDS, RAIN_OCCURRENCE
from atmosiq.time import timestamp, utc_hour

VERSION = 2
LIMIT = 2_000_000
PROVIDER_TYPES = {"gfs_live": "provider_forecast", "cams_live": "modeled_estimate"}
MODEL_METHODS = {
    "persistence": "persistence",
    "random_forest": "trained_model",
    "sarimax": "trained_model",
    "lstm": "trained_model",
    "operational_blend": "trained_model",
    "operational_pending": "unavailable",
}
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
IDENTIFIER = re.compile(r"[A-Za-z0-9_.-]+")
CHECKSUM = re.compile(r"[a-f0-9]{64}")
ALERT_CATEGORIES = {"air_quality", "temperature", "precipitation", "humidity", "uv", "wind"}
ACTIVITY_FIELDS = {
    "agent": ("agent", "status"),
    "report": ("title", "trigger", "text"),
    "llm_call": ("agent", "status"),
    "drift": ("metric", "type", "status"),
    "notification": ("drift_ref", "status"),
    "retraining": ("drift_ref", "status"),
}
FORECAST_FIELDS = (
    "output",
    "horizon",
    "valid_time",
    "status",
    "value",
    "model",
    "model_version",
    "provenance",
    "fallback_reason",
)


def canonical(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def finite(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def valid_value(output, value):
    if not finite(value):
        return False
    if output == "wind_direction_10m":
        return 0 <= value < 360
    _, lower, upper = FIELDS[RAIN_OCCURRENCE if output == "rain_probability" else output]
    return (lower is None or lower <= value) and (upper is None or value <= upper)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def forecast_method(model, mode):
    if mode == "demo":
        return "illustration"
    if model in PROVIDER_TYPES:
        return "provider_fallback"
    return MODEL_METHODS.get(model)


def project_forecasts(records, version):
    projected = []
    for row in sorted(records, key=lambda item: (item["output"], item["horizon"])):
        forecast = {field: row[field] for field in FORECAST_FIELDS}
        forecast["unit"] = UNITS[row["output"]]
        if version == VERSION:
            forecast.update(
                issue_time=row["issue_time"], method=forecast_method(row["model"], "live")
            )
        projected.append(forecast)
    return projected


def validate_provenance(row, mode, cutoff, version):
    model, status = row["model"], row["status"]
    reason, refs = row["fallback_reason"], row["provenance"]
    if (
        not text(model)
        or not text(row["model_version"])
        or not isinstance(refs, list)
        or not all(text(ref) and len(ref) <= 160 for ref in refs)
        or (status in {"ok", "fallback", "undefined"} and not refs)
        or (reason is not None and not text(reason))
        or (status == "fallback" and not reason)
        or (reason is not None and status not in {"fallback", "undefined"})
    ):
        raise ValueError("invalid forecast provenance")
    if mode == "demo":
        return
    method = forecast_method(model, mode)
    if method is None or bool(reason) != (method == "provider_fallback"):
        raise ValueError("contradictory forecast method or fallback provenance")
    if model == "operational_pending" and status not in {"unavailable", "stale", "failed"}:
        raise ValueError("an unqualified operational route cannot supply a value")
    model_version = row["model_version"]
    if not IDENTIFIER.fullmatch(model_version) or (
        version == VERSION and model not in PROVIDER_TYPES and not CHECKSUM.fullmatch(model_version)
    ):
        raise ValueError("invalid model version")
    if model in PROVIDER_TYPES and (model == "cams_live") != (row["output"] == "us_aqi"):
        raise ValueError("provider does not support the forecast output")
    if model == "operational_blend" and status == "ok":
        kinds = set()
        for ref in refs:
            kind, _, evidence = ref.partition(":")
            if kind == "operational-input":
                product, _, evidence = evidence.partition(":")
                if not IDENTIFIER.fullmatch(product):
                    raise ValueError("invalid operational forecast product")
            available, _, checksum = evidence.rpartition(":")
            if kind in kinds or not CHECKSUM.fullmatch(checksum) or timestamp(available) > cutoff:
                raise ValueError("invalid operational source or availability evidence")
            kinds.add(kind)
        if kinds != {"operational-input", "operational-observation"}:
            raise ValueError("operational forecast requires both causal inputs")
    for ref in refs:
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", ref):
            raise ValueError("invalid forecast reference")
        source, _, evidence = ref.partition(":")
        if source not in PROVIDER_TYPES and model not in PROVIDER_TYPES:
            continue
        available, _, checksum = evidence.rpartition(":")
        if (
            (model in PROVIDER_TYPES and source != model)
            or not CHECKSUM.fullmatch(checksum)
            or timestamp(available) > cutoff
        ):
            raise ValueError("invalid source or availability evidence")


def validate_activity_payload(kind, record, issue):
    if kind == "alert":
        required = ("title", "threshold_source", "alert_id", "unit", "transition")
    else:
        required = ACTIVITY_FIELDS[kind]
    if not all(text(record.get(field)) for field in required):
        raise ValueError("activity record is missing required fields")
    if kind not in ("alert", "report"):
        return
    if kind == "report":
        lists = ("alert_refs",)
    else:
        lists = ("limitations",)
        guidance, triggers = record.get("guidance"), record.get("triggers")
        thresholds = record.get("thresholds")
        if (
            record.get("category") not in ALERT_CATEGORIES
            or record["transition"] not in ("opened", "escalated", "resolved")
            or type(record.get("severity")) is not int
            or record["severity"] < 0
            or not isinstance(guidance, dict)
            or not all(isinstance(value, str) for value in guidance.values())
            or not isinstance(thresholds, list)
            or not thresholds
            or not all(finite(value) for value in thresholds)
            or not isinstance(triggers, list)
        ):
            raise ValueError("invalid advisory guidance")
        for row in triggers:
            valid = timestamp(row["valid_time"])
            if (
                not issue < valid <= issue + timedelta(hours=24)
                or not text(row["model"])
                or row["value"] is not None
                and not finite(row["value"])
            ):
                raise ValueError("invalid advisory forecast reference")
    for key in lists:
        values = record.get(key, [])
        if not isinstance(values, list) or not all(text(value) for value in values):
            raise ValueError("invalid activity references")


def envelope(content):
    validate(content)
    return {"schema_version": VERSION, "sha256": digest(content), "content": content}


def load(data):
    if len(data) > LIMIT:
        raise ValueError("public snapshot exceeds the size limit")
    value = json.loads(data)
    version = value["schema_version"]
    if type(version) is not int or version not in (1, VERSION):
        raise ValueError("invalid public snapshot version or checksum")
    if digest(value["content"]) != value["sha256"]:
        raise ValueError("invalid public snapshot version or checksum")
    validate(value["content"], version=version)
    return value["content"]


def validate(content, *, version=VERSION):
    generated = timestamp(content["generated_at"])
    mode = content["mode"]
    if mode not in ("live", "demo"):
        raise ValueError("invalid source mode")
    for section in ("current", "forecasts", "activity"):
        if not isinstance(content[section], list):
            raise ValueError("invalid publication section")
    issue = content["issue"]
    if issue is None and (content["forecasts"] or content["current"]):
        raise ValueError("forecast and current rows require an issue")
    origin = cutoff = utc_hour(generated)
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
            or not text(issue["portfolio_version"])
            or (
                version == VERSION
                and mode == "live"
                and not CHECKSUM.fullmatch(issue["portfolio_version"])
            )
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
                or (status in ("ok", "fallback")) != (value is not None)
                or (value is not None and not valid_value(output, value))
                or (status == "undefined" and output != "wind_direction_10m")
            ):
                raise ValueError("invalid forecast row")
            validate_provenance(row, mode, cutoff, version)
            if (version == VERSION or "issue_time" in row or "method" in row) and (
                timestamp(row["issue_time"]) != origin
                or row["method"] != forecast_method(row["model"], mode)
            ):
                raise ValueError("forecast issue or method differs")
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
        has_fallback = any(
            row["status"] == "fallback" or row["fallback_reason"] is not None
            for row in content["forecasts"]
        )
        if issue["state"] == "completed" and has_fallback != (issue["health"] == "degraded"):
            raise ValueError("provider fallback and issue health disagree")
    current_keys = set()
    for row in content["current"]:
        acquired = timestamp(row["acquired_at"])
        available = (
            timestamp(row["available_at"])
            if version == VERSION or "available_at" in row
            else acquired
        )
        source, record_type = row["source"], row["record_type"]
        known_provider_type = PROVIDER_TYPES.get(source)
        if (
            row["output"] not in UNITS
            or row["output"] in current_keys
            or row["unit"] != UNITS[row["output"]]
            or not valid_value(row["output"], row["value"])
            or timestamp(row["valid_time"]) != origin
            or not acquired <= available <= cutoff
            or record_type not in ("observation", "modeled_estimate", "provider_forecast")
            or not text(source)
            or (mode == "live" and not IDENTIFIER.fullmatch(source))
            or (mode == "live" and known_provider_type and record_type != known_provider_type)
            or (mode == "live" and (record_type == "modeled_estimate") != (source == "cams_live"))
            or (mode == "live" and record_type == "provider_forecast" and source != "gfs_live")
            or (source == "cams_live" and row["output"] != "us_aqi")
            or (source == "gfs_live" and row["output"] == "us_aqi")
            or (record_type == "observation" and acquired < origin)
        ):
            raise ValueError("invalid current condition")
        current_keys.add(row["output"])
    identities = set()
    runs = {}
    if len(content["activity"]) > 250:
        raise ValueError("public activity exceeds the row limit")
    for activity in content["activity"]:
        activity_issue = timestamp(activity["issue"])
        recorded = timestamp(activity["recorded_at"])
        run = activity["run_id"]
        if (
            activity["kind"] not in KINDS
            or not text(activity["event_id"])
            or not text(run)
            or activity["event_id"] in identities
            or not isinstance(activity["record"], dict)
            or activity_issue != utc_hour(activity_issue)
            or not activity_issue <= min(origin, recorded)
            or run in runs
            and runs[run] != activity_issue
            or activity.get("location", "lahore") != "lahore"
            or (version == VERSION and activity.get("location") != "lahore")
            or (version == VERSION and recorded > generated)
        ):
            raise ValueError("invalid activity record")
        validate_activity_payload(activity["kind"], activity["record"], activity_issue)
        runs[run] = activity_issue
        identities.add(activity["event_id"])
