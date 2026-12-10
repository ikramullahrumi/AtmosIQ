"""Hourly target keys and chronological label masks for Lahore."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from atmosiq.analysis import CALM_WIND_LIMIT, timestamp
from atmosiq.features import CITY, physical_value
from atmosiq.ingestion.backfill import RAIN_EVENT_MM
from atmosiq.ingestion.hourly import utc_key
from atmosiq.ingestion.operational import HOUR, utc_hour

OUTPUTS = {
    "us_aqi": "us_aqi",
    "temperature_2m": "temperature_2m",
    "precipitation": "precipitation",
    "rain_probability": "rain",
    "relative_humidity_2m": "relative_humidity_2m",
    "uv_index": "uv_index",
    "wind_speed_10m": "wind_speed_10m",
    "wind_direction_10m": "wind_direction_10m",
}
HORIZONS = range(1, 25)


@dataclass(frozen=True)
class Split:
    name: str
    start: datetime
    end: datetime


SPLITS = (
    Split("train", datetime(2024, 12, 1, tzinfo=UTC), datetime(2026, 6, 1, tzinfo=UTC)),
    Split("validation", datetime(2026, 6, 1, tzinfo=UTC), datetime(2026, 9, 1, tzinfo=UTC)),
    Split("test", datetime(2026, 9, 1, tzinfo=UTC), datetime(2026, 12, 1, tzinfo=UTC)),
)


@dataclass(frozen=True)
class Label:
    value: float | None
    source: str
    kind: str
    status: str = "candidate_proxy"
    available_at: datetime | None = None

    def usable(self, cutoff: datetime) -> bool:
        return (
            self.value is not None
            and self.status in {"measured", "validated_proxy"}
            and self.available_at is not None
            and self.available_at.utcoffset() is not None
            and self.available_at <= cutoff
        )


def load_archive(history: Path, manifest: Path) -> tuple[dict, str, datetime | None]:
    data = history.read_bytes()
    metadata = json.loads(manifest.read_text(encoding="utf-8-sig"))
    checksum = sha256(data).hexdigest()
    if metadata["dataset_sha256"] != checksum:
        raise ValueError("historical snapshot differs from its acquisition manifest")
    completed = [
        timestamp(run["finished_at_utc"])
        for run in metadata["acquisition_runs"]
        if run["status"] == "complete"
    ]
    return json.loads(data), checksum, max(completed, default=None)


def historical_labels(snapshot: dict, *, known_by: datetime | None = None) -> dict:
    """Keep historical values as candidates, even when a later receipt date is known."""
    if known_by is not None and known_by.utcoffset() is None:
        raise ValueError("label availability must include a timezone")
    sources = snapshot["field_sources"]
    provenance = {
        source: rows[0]["record_type"] for source, rows in snapshot["source_provenance"].items()
    }
    labels = {}
    for row in snapshot["records"]:
        valid = timestamp(row["timestamp_utc"])
        if valid != utc_hour(valid) or valid in labels:
            raise ValueError("historical labels must have unique hourly UTC keys")
        outputs = {}
        wind_speed = physical_value("wind_speed_10m", row.get("wind_speed_10m"))
        for output, field in OUTPUTS.items():
            value = physical_value(field, row.get(field))
            if value is not None and output == "rain_probability":
                value = int(value >= RAIN_EVENT_MM)
            if value is not None and output == "wind_direction_10m":
                value = (
                    value % 360
                    if wind_speed is not None and wind_speed >= CALM_WIND_LIMIT
                    else None
                )
            source = sources[field]
            outputs[output] = Label(value, source, provenance[source], available_at=known_by)
        labels[valid] = outputs
    return labels


def _status(
    output: str, label: Label | None, valid: datetime, split: Split, cutoff: datetime
) -> str:
    if valid >= split.end:
        return "split_boundary"
    if label is None or label.value is None:
        return "missing"
    if label_value(output, label) is None:
        return "invalid"
    if label.status not in {"measured", "validated_proxy"}:
        return "candidate_proxy"
    return "usable" if label.usable(cutoff) and label.available_at >= valid else "unavailable"


def label_value(output: str, label: Label) -> float | None:
    field = "rain_event" if output == "rain_probability" else OUTPUTS[output]
    value = physical_value(field, label.value)
    return value % 360 if output == "wind_direction_10m" and value is not None else value


def target_rows(hour: datetime, split: Split, labels: dict, *, cutoff: datetime | None = None):
    if hour != utc_hour(hour) or not split.start <= hour < split.end:
        raise ValueError("issue hour must be an hourly key in its split")
    if cutoff is not None and cutoff.utcoffset() is None:
        raise ValueError("label cutoff must include a timezone")
    cutoff = min(cutoff, split.end) if cutoff is not None else split.end
    for horizon in HORIZONS:
        valid = hour + horizon * HOUR
        for output in OUTPUTS:
            label = labels.get(valid, {}).get(output)
            status = _status(output, label, valid, split, cutoff)
            # Never materialize a label from the next partition in the earlier partition.
            candidate = label if status != "split_boundary" else None
            value = label_value(output, candidate) if candidate is not None else None
            yield {
                "location_id": CITY,
                "issue_hour_utc": utc_key(hour),
                "partition": split.name,
                "horizon_hours": horizon,
                "output": output,
                "target_valid_time_utc": utc_key(valid),
                "target_value": value if status == "usable" else None,
                "candidate_value": value,
                "source": candidate.source if candidate is not None else None,
                "source_kind": candidate.kind if candidate is not None else None,
                "known_available_by_utc": (
                    candidate.available_at.isoformat()
                    if candidate and candidate.available_at
                    else None
                ),
                "status": status,
            }


def split_manifest(labels: dict) -> dict:
    """Count candidate, masked and eligible target keys without writing a large target grid."""
    result = {}
    for split in SPLITS:
        hours = (split.end - split.start) // HOUR
        outputs = {field: {} for field in OUTPUTS}
        for horizon in HORIZONS:
            counts = {
                field: {
                    status: 0
                    for status in (
                        "split_boundary",
                        "missing",
                        "invalid",
                        "candidate_proxy",
                        "unavailable",
                        "usable",
                    )
                }
                for field in OUTPUTS
            }
            for offset in range(hours):
                valid = split.start + (offset + horizon) * HOUR
                row = labels.get(valid, {})
                for output, counter in counts.items():
                    counter[_status(output, row.get(output), valid, split, split.end)] += 1
            for output, counter in counts.items():
                outputs[output][str(horizon)] = counter
        result[split.name] = {
            "start_utc": utc_key(split.start),
            "end_exclusive_utc": utc_key(split.end),
            "raw_issue_hours": hours,
            "outputs": outputs,
        }
    return {
        "schema_version": 1,
        "partitions": result,
        "test_usage": "held_out",
        "rain_event_threshold_mm": RAIN_EVENT_MM,
        "rain_probability_label": "binary occurrence from liquid rainfall",
        "precipitation_amount_label": "total precipitation, including rain, showers and snow",
    }
