"""Build Lahore features using only records available at each issue cutoff."""

from calendar import isleap
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from math import atan2, cos, degrees, hypot, isfinite, radians, sin, tau
from pathlib import Path
from statistics import mean
from typing import Literal

from atmosiq.domain import CALM_WIND_LIMIT, FIELDS
from atmosiq.domain import CITY as CITY
from atmosiq.ingestion.operational import LIVE_AQI, LIVE_WEATHER, read_issue
from atmosiq.time import HOUR, timestamp, utc_hour, utc_key
from atmosiq.time import LOCAL_TIME as LOCAL_TIME

METRICS = tuple(field for field in FIELDS if field != "rain_event")
LAGS = (1, 3, 24)
WINDOWS = (6, 24)
CARRY_LIMIT_HOURS = {"temperature_2m": 2, "relative_humidity_2m": 2, "wind_speed_10m": 2}
FEATURE_HISTORY = max(max(LAGS), max(WINDOWS) - 1, 1)
FEATURE_LOOKBACK = FEATURE_HISTORY + max(CARRY_LIMIT_HOURS.values())
RecordEvidence = Literal["acquisition", "publication", "assumption", "unresolved"]
Track = Literal["verified", "assumed", "retrospective"]


@dataclass(frozen=True)
class Record:
    field: str
    value: float | None
    valid_at: datetime
    source: str
    kind: str
    acquired_at: datetime | None = None
    available_at: datetime | None = None
    provider_run: datetime | None = None
    evidence: RecordEvidence = "unresolved"
    evidence_ref: str | None = None
    published_issue_at: datetime | None = None

    def eligibility(self, issue: datetime, track: Track) -> str | None:
        if self.valid_at != utc_hour(self.valid_at):
            raise ValueError("record valid time must be an exact hour")
        times = (
            issue,
            self.acquired_at,
            self.available_at,
            self.provider_run,
            self.published_issue_at,
        )
        if any(value is not None and value.utcoffset() is None for value in times):
            raise ValueError("record and issue timestamps must include timezones")
        if track == "retrospective" or self.evidence == "unresolved" or self.available_at is None:
            return None
        if self.available_at > issue or not self.evidence_ref:
            return None
        if self.published_issue_at is not None and self.published_issue_at > issue:
            return None
        if self.provider_run is not None and self.provider_run > self.available_at:
            return None
        is_forecast = self.kind in {"archived_forecast", "provider_forecast"}
        if not is_forecast and self.kind != "modeled_aqi" and self.available_at < self.valid_at:
            return None
        if self.evidence == "acquisition":
            if self.acquired_at is None or self.available_at < self.acquired_at:
                return None
            return "verified"
        # A historical forecast needs identity of the actual run tied to the evidence.
        if is_forecast and self.provider_run is None:
            return None
        if self.evidence == "publication":
            return "verified"
        if self.evidence == "assumption" and track == "assumed":
            return "assumed"
        return None


def physical_value(field: str, value: float | None) -> float | None:
    unit, lower, upper = FIELDS[field]
    if (
        value is None
        or isinstance(value, bool)
        or not isinstance(value, int | float)
        or not isfinite(value)
        or (lower is not None and value < lower)
        or (upper is not None and value > upper)
    ):
        return None
    if unit == "binary" and value not in (0, 1):
        return None
    return value


def capture_records(source: dict, issued: datetime, path: Path) -> list[Record]:
    acquired = timestamp(source["acquired_at_utc"])
    available = timestamp(source["available_at_utc"])
    run = timestamp(source["provider_run_utc"]) if source["provider_run_utc"] else None
    records = []
    for item in source["records"]:
        valid = timestamp(item["timestamp_utc"])
        records.extend(
            Record(
                field,
                item[field],
                valid,
                source["source"],
                source["provenance"]["record_type"],
                acquired,
                available,
                run,
                "acquisition",
                path.as_posix(),
                issued,
            )
            for field in METRICS
            if field in item
        )
    return records


def captured_records(root: Path, *, include_legacy: bool = False) -> list[Record]:
    """Read published captures, retaining their revisions and acquisition evidence."""
    records = []
    for issue_file in sorted(root.glob("*/issue.json")):
        saved = read_issue(issue_file, include_legacy=include_legacy)
        if saved is None:
            continue
        issue, sources = saved
        issued = timestamp(issue["issued_at_utc"])
        directory = issue_file.parent
        if issue["schema_version"] == 2:
            directory = directory / "attempts" / issue["attempt"]
        for source in sources:
            records.extend(capture_records(source, issued, directory / f"{source['source']}.json"))
    return records


def _capture_identity(record: Record) -> tuple:
    return (
        record.source,
        record.evidence_ref,
        record.acquired_at,
        record.available_at,
        record.provider_run,
        record.published_issue_at,
    )


def _calendar(hour: datetime) -> dict:
    local = hour.astimezone(LOCAL_TIME)
    day_phase = tau * local.hour / 24
    year_phase = (
        tau * (local.timetuple().tm_yday - 1 + local.hour / 24) / (365 + isleap(local.year))
    )
    return {
        "hour": local.hour,
        "day": local.day,
        "weekday": local.weekday(),
        "month": local.month,
        "daily_sin": sin(day_phase),
        "daily_cos": cos(day_phase),
        "annual_sin": sin(year_phase),
        "annual_cos": cos(year_phase),
    }


def circular_mean(angles: Sequence[float]) -> float | None:
    if not angles:
        return None
    x = mean(cos(radians(value)) for value in angles)
    y = mean(sin(radians(value)) for value in angles)
    if hypot(x, y) <= 1e-12:
        return None
    angle = degrees(atan2(y, x)) % 360
    return 0.0 if angle == 360 else angle


def feature_row(
    records: list[Record], hour: datetime, cutoff: datetime, *, track: Track = "verified"
) -> dict:
    """Compute a feature row with a fixed issue cutoff shared by all of its windows."""
    return _feature_row(records, hour, cutoff, track, frozen_archive=False)


def archive_feature_row(records: list[Record], hour: datetime) -> dict:
    """Replay frozen proxy values by valid time with unknown publication availability."""
    return _feature_row(records, hour, hour, "retrospective", frozen_archive=True)


def _feature_row(
    records: list[Record], hour: datetime, cutoff: datetime, track: Track, *, frozen_archive: bool
) -> dict:
    if hour != utc_hour(hour) or utc_hour(cutoff) != hour:
        raise ValueError("issue cutoff must be within its UTC reference hour")
    if track not in ("verified", "assumed", "retrospective"):
        raise ValueError(f"unknown availability track {track}")
    hour = utc_hour(hour)
    # Allow enough earlier history to impute the oldest lag without extending the window.
    selected = {}
    conflicts = set()
    bearings = {}
    earliest = hour - FEATURE_LOOKBACK * HOUR
    for record in records:
        if record.field not in METRICS or not earliest <= record.valid_at <= hour:
            continue
        if frozen_archive and record.valid_at != utc_hour(record.valid_at):
            raise ValueError("archive record valid time must be an exact hour")
        eligibility = "retrospective" if frozen_archive else record.eligibility(cutoff, track)
        if eligibility is None:
            continue
        if not frozen_archive and record.field == "wind_direction_10m":
            key = (record.valid_at, _capture_identity(record))
            if key in bearings and record != bearings[key][0]:
                raise ValueError(f"conflicting wind bearing at {utc_key(record.valid_at)}")
            bearings[key] = (record, eligibility)
            continue
        key = (record.field, record.valid_at)
        rank = (
            ()
            if frozen_archive
            else (
                eligibility == "verified",
                record.source == (LIVE_AQI.name if record.field == "us_aqi" else LIVE_WEATHER.name),
                record.available_at,
                record.acquired_at or record.available_at,
                record.provider_run or datetime.min.replace(tzinfo=UTC),
            )
        )
        previous = selected.get(key)
        if previous is None or rank > previous[0]:
            selected[key] = (rank, record, eligibility)
            conflicts.discard(key)
        elif rank == previous[0] and record != previous[1]:
            conflicts.add(key)
    if conflicts:
        field, valid = min(conflicts)
        raise ValueError(f"conflicting revision for {field} at {utc_key(valid)}")

    def point(field: str, valid: datetime) -> tuple[float | None, int | None, str, str | None]:
        for age in range(CARRY_LIMIT_HOURS.get(field, 0) + 1):
            current = selected.get((field, valid - age * HOUR))
            if field == "wind_direction_10m" and not frozen_archive:
                speed = selected.get(("wind_speed_10m", valid))
                pair = bearings.get((valid, _capture_identity(speed[1]))) if speed else None
                if pair is not None:
                    current = (None, *pair)
            if current is None:
                continue
            _, record, evidence = current
            value = physical_value(field, record.value)
            if value is None:
                continue
            if field == "wind_direction_10m":
                speed = selected.get(("wind_speed_10m", valid))
                speed_value = physical_value("wind_speed_10m", speed[1].value) if speed else None
                if (
                    speed_value is None
                    or speed_value < CALM_WIND_LIMIT
                    or speed[1].source != record.source
                ):
                    return None, None, "missing", None
                value %= 360
                if speed[2] == "assumed":
                    evidence = "assumed"
            return value, age, evidence, record.source
        return None, None, "missing", None

    fields = _calendar(hour)
    for field in METRICS:
        circular = field == "wind_direction_10m"
        points = [point(field, hour - index * HOUR) for index in range(FEATURE_HISTORY + 1)]
        value, age, eligibility, source = points[0]
        fields.update(
            {
                field: value,
                f"{field}_missing": value is None or bool(age),
                f"{field}_imputed": age is not None and age > 0,
                f"{field}_age_hours": age,
                f"{field}_availability": eligibility,
                f"{field}_source": source,
            }
        )
        for lag in LAGS:
            lagged, lag_age, lag_eligibility, lag_source = points[lag]
            fields.update(
                {
                    f"{field}_lag_{lag}h": lagged,
                    f"{field}_lag_{lag}h_imputed": lag_age is not None and lag_age > 0,
                    f"{field}_lag_{lag}h_availability": lag_eligibility,
                    f"{field}_lag_{lag}h_source": lag_source,
                }
            )
        previous = points[1][0]
        change = value - previous if value is not None and previous is not None else None
        fields[f"{field}_change_1h"] = (
            (change + 180) % 360 - 180 if circular and change is not None else change
        )
        for width in WINDOWS:
            window = points[:width]
            amounts = [item[0] for item in window if item[0] is not None]
            prefix = f"{field}_rolling_{width}h"
            fields[f"{prefix}_count"] = len(amounts)
            fields[f"{prefix}_imputed_count"] = sum(
                item[1] is not None and item[1] > 0 for item in window
            )
            fields[f"{prefix}_assumed_count"] = sum(item[2] == "assumed" for item in window)
            fields[f"{prefix}_mean"] = (
                (circular_mean(amounts) if circular else mean(amounts))
                if len(amounts) == width
                else None
            )
        if circular:
            fields[f"{field}_sin"] = sin(radians(value)) if value is not None else None
            fields[f"{field}_cos"] = cos(radians(value)) if value is not None else None

    return {
        "location_id": CITY,
        "issue_hour_utc": utc_key(hour),
        "issued_at_utc": cutoff.astimezone(UTC).isoformat(),
        "track": track,
        "features": fields,
    }
