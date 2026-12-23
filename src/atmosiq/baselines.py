"""Lahore climatology and same-hour-yesterday persistence baselines."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from statistics import mean

from atmosiq.config import LAHORE_TIMEZONE
from atmosiq.domain import CALM_WIND_LIMIT, FIELDS, RAIN_EVENT_MM
from atmosiq.evaluation import DIRECTION, RAIN, ForecastKey
from atmosiq.features import CITY, LOCAL_TIME, Record, Track, circular_mean, physical_value
from atmosiq.ingestion.providers.historical_sources import AQI, UV, WEATHER
from atmosiq.protocol import origin_stop
from atmosiq.targets import HORIZONS, OUTPUTS, SPLITS, Split, historical_labels
from atmosiq.time import HOUR, utc_hour

POLICY_VERSION = "lahore-proxy-v1"
MIN_SAMPLES = 10
PERSISTENCE_HOURS = 24
SOURCE_LIMITS = {
    WEATHER.name: "ERA5 reanalysis on a grid. One-site temperature and humidity diagnostics only.",
    AQI.name: "Modeled CAMS US AQI. The one-site PM2.5 comparison cannot validate composite AQI.",
    UV.name: "Stitched GFS UV forecast. No independent UV validation or per-hour product version.",
}


def proxy_targets(snapshot: dict, acquired_at: datetime, archive_cutoff: datetime) -> tuple:
    """Admit only the listed products for frozen-archive research."""
    if acquired_at.utcoffset() is None or archive_cutoff.utcoffset() is None:
        raise ValueError("archive timestamps must include timezones")
    if acquired_at > archive_cutoff:
        raise ValueError("frozen archive was unavailable by the experiment cutoff")
    products = {field: source for source in (WEATHER, UV, AQI) for field in source.fields}
    provenance = snapshot["source_provenance"]
    units = snapshot["units"]
    matrix = {}
    for output, field in OUTPUTS.items():
        product = products[field]
        source = snapshot["field_sources"][field]
        windows = provenance.get(source, [])
        if (
            source != product.name
            or not windows
            or any(
                (row["model"], row["record_type"]) != (product.model, product.record_type)
                for row in windows
            )
            or units[field] != FIELDS[field][0]
        ):
            raise ValueError(f"unapproved product, record type or unit for {output}")
        matrix[output] = {
            "status": "research_proxy",
            "track": "retrospective",
            "source": source,
            "product": product.model,
            "record_type": product.record_type,
            "field": field,
            "source_unit": units[field],
            "target_unit": "probability (binary reference)" if output == RAIN else units[field],
            "target_semantics": (
                f"liquid rain occurrence at or above {RAIN_EVENT_MM} mm"
                if output == RAIN
                else {
                    "precipitation": "total precipitation over the preceding hour",
                    DIRECTION: "bearing in [0, 360), conditioned on non-calm wind",
                    "us_aqi": "CAMS modeled index on the US AQI scale",
                }.get(output, "archived field at target valid time")
            ),
            "archive_acquired_by_utc": acquired_at.isoformat(),
            "independent_validation_limit": SOURCE_LIMITS[source],
        }
    labels = historical_labels(snapshot)
    if any(valid > acquired_at for valid in labels):
        raise ValueError("archive acquisition precedes a target valid time")
    return {
        valid: {out: label.value for out, label in row.items()} for valid, row in labels.items()
    }, matrix


def issue_hours(split: Split, horizon: int):
    hours = (origin_stop(split, horizon) - split.start) // HOUR
    return (split.start + i * HOUR for i in range(hours))


def proxy_counts(targets: dict, *, splits: tuple[Split, ...] | None = None) -> dict:
    """Count eligible target keys and common-key persistence coverage, including held-out counts."""
    result = {}
    for split in splits if splits is not None else SPLITS:
        counts = {output: {} for output in OUTPUTS}
        for horizon in HORIZONS:
            valid_times = [issue + horizon * HOUR for issue in issue_hours(split, horizon)]
            pairs = [
                (targets.get(t, {}), targets.get(t - PERSISTENCE_HOURS * HOUR, {}))
                for t in valid_times
            ]
            for output in OUTPUTS:
                eligible = sum(observed.get(output) is not None for observed, _ in pairs)
                paired = sum(
                    observed.get(output) is not None and prior.get(output) is not None
                    for observed, prior in pairs
                )
                counts[output][horizon] = {
                    "eligible_targets": eligible,
                    "persistence_pairs": paired,
                }
        result[split.name] = {
            "start_utc": split.start.isoformat(),
            "end_exclusive_utc": split.end.isoformat(),
            "raw_issue_hours": (split.end - split.start) // HOUR,
            "outputs": counts,
        }
    return result


def _calendar_groups(valid: datetime) -> tuple[tuple[int, int], ...]:
    local = valid.astimezone(LOCAL_TIME)
    return (local.month, local.hour), (0, local.hour), (0, -1)


@dataclass(frozen=True)
class Climatology:
    groups: dict
    min_samples: int

    def predict(self, key: ForecastKey) -> tuple[float | None, str]:
        if key.location != CITY:
            raise ValueError("Lahore climatology requires a Lahore forecast key")
        for group, level in zip(
            _calendar_groups(key.valid_time), ("month_hour", "hour", "training_wide"), strict=True
        ):
            row = self.groups[key.output].get(group)
            if row is not None and row["value"] is not None:
                return row["value"], level
        return None, "no_supported_group"

    def snapshot(self) -> dict:
        return {
            "min_samples": self.min_samples,
            "timezone": LAHORE_TIMEZONE,
            "outputs": {
                output: [
                    {"month": month or None, "hour": hour if hour >= 0 else None, **row}
                    for (month, hour), row in sorted(groups.items())
                ]
                for output, groups in self.groups.items()
            },
        }


def fit_climatology(
    targets: dict, *, min_samples: int = MIN_SAMPLES, train: Split | None = None
) -> Climatology:
    if type(min_samples) is not int or min_samples < 1:
        raise ValueError("minimum climatology samples must be a positive integer")
    train = train or SPLITS[0]
    bins = {output: defaultdict(list) for output in OUTPUTS}
    for valid in sorted(targets):
        if not train.start < valid < train.end:
            continue
        groups = _calendar_groups(valid)
        for output, value in targets[valid].items():
            if value is not None:
                for group in groups:
                    bins[output][group].append(value)
    estimates = {}
    for output, groups in bins.items():
        estimates[output] = {}
        for group, samples in groups.items():
            value = None
            reason = "insufficient_samples"
            if len(samples) >= min_samples:
                value = circular_mean(samples) if output == DIRECTION else mean(samples)
                reason = "undefined_circular_mean" if value is None else None
            estimates[output][group] = {
                "value": value,
                "samples": len(samples),
                "missing_reason": reason,
            }
    return Climatology(estimates, min_samples)


def persistence(
    key: ForecastKey,
    *,
    track: Track,
    retrospective: dict | None = None,
    records: dict[datetime, dict[str, Record]] | None = None,
    issued_at: datetime | None = None,
) -> float | None:
    """Read the exact previous-day valid hour under the chosen predictor policy."""
    if key.location != CITY:
        raise ValueError("Lahore persistence requires a Lahore forecast key")
    prior = key.valid_time - PERSISTENCE_HOURS * HOUR
    cutoff = issued_at if issued_at is not None else key.issue_hour
    if utc_hour(cutoff) != key.issue_hour or prior > cutoff:
        raise ValueError("persistence needs an actual cutoff within its issue hour")
    if track == "retrospective":
        return retrospective.get(prior, {}).get(key.output) if retrospective is not None else None
    if track not in ("assumed", "verified"):
        raise ValueError(f"unknown experiment track {track}")
    row = records.get(prior, {}) if records is not None else {}
    field = OUTPUTS[key.output]
    record = row.get(field)
    if (
        record is None
        or record.field != field
        or record.valid_at != prior
        or record.eligibility(cutoff, track) is None
    ):
        return None
    value = physical_value(field, record.value)
    if value is None:
        return None
    if key.output == RAIN:
        return int(value >= RAIN_EVENT_MM)
    if key.output == DIRECTION:
        speed = row.get("wind_speed_10m")
        if (
            speed is None
            or speed.field != "wind_speed_10m"
            or speed.valid_at != prior
            or speed.source != record.source
            or speed.eligibility(cutoff, track) is None
        ):
            return None
        magnitude = physical_value(speed.field, speed.value)
        return value % 360 if magnitude is not None and magnitude >= CALM_WIND_LIMIT else None
    return value
