"""Point-in-time Lahore forecast requests, versioned routing and forecast records."""

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from math import isfinite

from atmosiq.baselines import persistence
from atmosiq.domain import CALM_WIND_LIMIT, CITY, FIELDS
from atmosiq.evaluation import DIRECTION, RAIN, ForecastKey
from atmosiq.features import physical_value
from atmosiq.ingestion.operational import LIVE_AQI, LIVE_WEATHER
from atmosiq.ingestion.providers.historical_sources import AQI, UV, WEATHER
from atmosiq.model_selection import document_hash
from atmosiq.solar import constrain_uv
from atmosiq.targets import HORIZONS, OUTPUTS
from atmosiq.time import HOUR, as_utc, utc_hour

CANDIDATE_OUTPUTS = {
    "random_forest": {"us_aqi", "precipitation"},
    "lstm": {RAIN, "uv_index"},
    "sarimax": {"wind_speed_10m"},
    "persistence": set(OUTPUTS),
    "operational_blend": set(OUTPUTS),
    "operational_pending": set(OUTPUTS),
}
SOURCES = {item.name: item for item in (LIVE_AQI, LIVE_WEATHER, AQI, UV, WEATHER)}
ISSUE_KEYS = frozenset((output, horizon) for output in OUTPUTS for horizon in HORIZONS)
SPEED = "wind_speed_10m"
RAIN_FALLBACK = "precipitation_probability"
COMPLETE_STATUSES = {"ok", "fallback", "undefined"}
PROVIDER_MODELS = (LIVE_WEATHER.name, LIVE_AQI.name)


def time_key(value):
    return as_utc(value).isoformat(timespec="microseconds").replace("+00:00", "Z")


def unit(output):
    return "probability" if output == RAIN else FIELDS[OUTPUTS[output]][0] or "dimensionless"


def bounded_value(output, value):
    if value is None:
        return None
    if output == RAIN:
        return (
            value if type(value) in (int, float) and isfinite(value) and 0 <= value <= 1 else None
        )
    return physical_value(OUTPUTS[output], value)


@dataclass(frozen=True)
class Routing:
    routes: dict[str, str]
    versions: dict[str, str]

    def __post_init__(self):
        if self.routes.keys() != OUTPUTS.keys() or self.versions.keys() != set(
            self.routes.values()
        ):
            raise ValueError("routing must pin exactly the eight outputs and the models they use")
        for output, model in self.routes.items():
            version = self.versions[model]
            if output not in CANDIDATE_OUTPUTS.get(model, ()) or not (
                len(version) == 64 and all(char in "0123456789abcdef" for char in version)
            ):
                raise ValueError("unsupported model route or invalid generation pin")
        object.__setattr__(self, "routes", dict(self.routes))
        object.__setattr__(self, "versions", dict(self.versions))

    @property
    def version(self):
        return document_hash({"schema_version": 1, **asdict(self)})

    def snapshot(self):
        return {"schema_version": 1, "version": self.version, **asdict(self)}

    @classmethod
    def restore(cls, data):
        route = cls(data["routes"], data["versions"])
        if data != route.snapshot():
            raise ValueError("routing manifest identity differs")
        return route


@dataclass(frozen=True)
class Issue:
    location: str
    issue: datetime
    cutoff: datetime
    portfolio_version: str

    def __post_init__(self):
        if (
            self.location != CITY
            or self.issue != utc_hour(self.issue)
            or utc_hour(self.cutoff) != self.issue
            or len(self.portfolio_version) != 64
            or any(char not in "0123456789abcdef" for char in self.portfolio_version)
        ):
            raise ValueError("expected a Lahore issue hour, its UTC cutoff and a routing identity")
        object.__setattr__(self, "issue", as_utc(self.issue))
        object.__setattr__(self, "cutoff", as_utc(self.cutoff))

    @property
    def key(self):
        return self.location, time_key(self.issue), self.portfolio_version


@dataclass(frozen=True)
class Forecast:
    output: str
    horizon: int
    value: float | None
    model: str
    model_version: str
    status: str
    provenance: tuple[str, ...] = ()
    reason: str | None = None
    fallback_reason: str | None = None

    def row(self, issue):
        if type(self.horizon) is not int or (self.output, self.horizon) not in ISSUE_KEYS:
            raise ValueError("forecast key lies outside the issue schema")
        present = self.status in ("ok", "fallback")
        if (
            self.status not in COMPLETE_STATUSES | {"unavailable", "stale", "failed"}
            or present != (self.value is not None)
            or (present and bounded_value(self.output, self.value) is None)
            or (self.status == "undefined" and (self.output, self.reason) != (DIRECTION, "calm"))
            or (self.status == "fallback" and not self.fallback_reason)
            or (self.fallback_reason is not None and self.status not in ("fallback", "undefined"))
            or (self.status == "fallback" and self.model not in PROVIDER_MODELS)
            or (self.model in PROVIDER_MODELS and not self.provenance)
            or (self.status != "ok" and not self.reason)
            or not self.model
            or not self.model_version
            or any(not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,160}", ref) for ref in self.provenance)
        ):
            raise ValueError("invalid forecast value, status or provenance")
        return {
            **asdict(self),
            "provenance": list(self.provenance),
            "location": issue.location,
            "issue_time": time_key(issue.issue),
            "valid_time": time_key(issue.issue + self.horizon * HOUR),
            "acquisition_cutoff": time_key(issue.cutoff),
            "portfolio_version": issue.portfolio_version,
            "unit": unit(self.output),
        }


def reference(record):
    # Keep the source and an opaque stable reference. Raw paths or URLs may carry credentials.
    digest = document_hash(record.evidence_ref)
    return f"{record.source}:{time_key(record.available_at)}:{digest}"


def capture_identity(record):
    return (
        record.source,
        record.evidence_ref,
        record.available_at,
        record.acquired_at,
        record.provider_run,
        record.published_issue_at,
    )


class Inputs:
    """Verified capture revisions indexed without admitting data after the issue cutoff."""

    def __init__(self, records, issue):
        self.issue = issue
        self.records = {}
        for record in records:
            source = SOURCES.get(record.source)
            if (
                source is None
                or record.kind != source.record_type
                or record.field not in source.fields
            ):
                continue
            if (
                record.valid_at > issue.issue + 24 * HOUR
                or record.eligibility(issue.cutoff, "verified") != "verified"
            ):
                continue
            if record.acquired_at is None or record.acquired_at > issue.cutoff:
                continue
            # A provider fallback must come from the capture issued for this forecast hour.
            key = record.source, record.field, record.valid_at
            previous = self.records.get(key)
            rank = (
                record.available_at,
                record.acquired_at,
                record.provider_run or record.acquired_at,
            )
            if previous is not None:
                prior = (
                    previous.available_at,
                    previous.acquired_at,
                    previous.provider_run or previous.acquired_at,
                )
                if prior > rank:
                    continue
                if prior == rank and record != previous:
                    raise ValueError("conflicting operational revisions at the same cutoff")
            self.records[key] = record

    def weather(self, field, time):
        names = (WEATHER.name, LIVE_WEATHER.name)
        return self.get(field, time, names)

    def get(self, field, time, sources):
        for source in sources:
            if (record := self.records.get((source, field, time))) is not None:
                return record
        return None

    def historical(self, field, time, *, matching=True):
        if time > self.issue.issue:
            return None
        if field == "us_aqi":
            names = (LIVE_AQI.name, AQI.name)
        elif field == "uv_index":
            names = (LIVE_WEATHER.name, UV.name)
        else:
            names = (WEATHER.name,) if matching else (WEATHER.name, LIVE_WEATHER.name)
        return self.get(field, time, names)

    def provider(self, key):
        source = LIVE_AQI if key.output == "us_aqi" else LIVE_WEATHER
        field = RAIN_FALLBACK if key.output == RAIN else OUTPUTS[key.output]
        record = self.get(field, key.valid_time, (source.name,))
        if record is None:
            return None, (), "provider_input_missing"
        if (
            record.published_issue_at is None
            or utc_hour(record.published_issue_at) != self.issue.issue
        ):
            return None, (), "stale_provider_capture"
        value = record.value
        refs = (reference(record),)
        if key.output == DIRECTION:
            speed = self.get(SPEED, key.valid_time, (source.name,))
            if speed is None or capture_identity(speed) != capture_identity(record):
                return None, (), "wind_pair_missing"
            if physical_value(SPEED, speed.value) is None:
                return None, (), "wind_pair_missing"
            refs += (reference(speed),)
            if speed.value < CALM_WIND_LIMIT:
                return None, refs, "calm"
            value = physical_value(DIRECTION, value)
            if value is not None:
                value %= 360
        elif key.output == RAIN:
            value = (
                value / 100
                if type(value) in (int, float) and isfinite(value) and 0 <= value <= 100
                else None
            )
        if bounded_value(key.output, value) is None:
            return None, (), "provider_value_invalid"
        return value, refs, None

    def prior(self, key):
        valid = key.valid_time - 24 * HOUR
        field = OUTPUTS[key.output]
        row = {field: self.historical(field, valid, matching=False)}
        record = row[field]
        if record is None:
            return None, (), "persistence_input_missing"
        refs = (reference(record),)
        if field == DIRECTION:
            speed = self.get(SPEED, valid, (record.source,))
            if speed is None or capture_identity(speed) != capture_identity(record):
                return None, (), "wind_pair_missing"
            speed_value = physical_value(SPEED, speed.value)
            if speed_value is None:
                return None, (), "wind_pair_missing"
            refs += (reference(speed),)
            if speed_value < CALM_WIND_LIMIT:
                return None, refs, "calm"
            row[SPEED] = speed
        value = persistence(
            key, track="verified", records={valid: row}, issued_at=self.issue.cutoff
        )
        return value, refs, None if value is not None else "persistence_value_invalid"


class ModelUnavailable(ValueError):
    """A candidate has a known compatibility or availability limitation."""


def forecast(issue, routing, records, predictors, *, provider_fallback=()):
    """Route one issue and return every forecast key with explicit unavailable states."""
    if routing.version != issue.portfolio_version:
        raise ValueError("issue portfolio version differs from the routing manifest")
    approved = frozenset(provider_fallback)
    if not approved <= OUTPUTS.keys():
        raise ValueError("unknown output in provider fallback policy")
    inputs = Inputs(records, issue)
    result = []
    for output, model in routing.routes.items():
        version = routing.versions[model]
        candidate = predictors.get((model, version))
        missing = (
            "operational_model_unqualified"
            if model == "operational_pending"
            else "model_unavailable"
        )
        values, refs = {}, ()
        if model != "persistence" and candidate is not None:
            try:
                values, refs = candidate(output, inputs)
            except ModelUnavailable as error:
                missing = str(error)
            else:
                missing = "candidate_prediction_missing"
        for horizon in HORIZONS:
            key = ForecastKey(issue.issue, output, horizon, issue.location)
            if model == "persistence":
                value, sources, reason = inputs.prior(key)
            else:
                value, reason = bounded_value(output, values.get(horizon)), missing
                sources = refs.get(horizon, ()) if isinstance(refs, Mapping) else refs
            name, identity, fallback = model, version, None
            status = (
                "ok" if value is not None else "undefined" if reason == "calm" else "unavailable"
            )
            if status == "unavailable" and output in approved:
                alternative, provenance, failure = inputs.provider(key)
                if alternative is not None or failure == "calm":
                    source = LIVE_AQI if output == "us_aqi" else LIVE_WEATHER
                    value, sources = alternative, provenance
                    name, identity = source.name, source.model
                    status = "fallback" if failure is None else "undefined"
                    fallback = reason
                    reason = failure or "provider_forecast"
                elif failure == "stale_provider_capture":
                    status, reason = "stale", failure
                else:
                    reason = f"{reason}/{failure}"
            if value is not None and output == "uv_index":
                value = constrain_uv(value, key.valid_time)
            result.append(
                Forecast(
                    output,
                    horizon,
                    value,
                    name,
                    identity,
                    status,
                    sources,
                    None if status == "ok" else reason,
                    fallback,
                )
            )
    return tuple(result)
