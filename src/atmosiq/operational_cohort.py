"""Build source-bound comparison rows and fit isolated operational candidates."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from re import fullmatch
from statistics import median
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from atmosiq.domain import CALM_WIND_LIMIT, RAIN_EVENT_MM
from atmosiq.evaluation import (
    ForecastKey,
    angular_error,
    evaluate_group,
    scientific_summary,
    selection_loss,
)
from atmosiq.forecast import DIRECTION, RAIN, bounded_value
from atmosiq.publication import canonical
from atmosiq.solar import constrain_uv
from atmosiq.targets import HORIZONS, OUTPUTS, Label, Split, label_value
from atmosiq.time import HOUR, timestamp, utc_hour
from atmosiq.training import PARTITIONS

VERIFIED = frozenset({"receipt", "versioned_publication"})
GFS_PRODUCT = {"id": "noaa-gfs-forecast", "version": "0.2.7"}
GFS_POINT = {"latitude": 31.5, "longitude": 74.5}
GFS_GRID = {"latitudeIndex": 234, "longitudeIndex": 1018}
GFS_UNITS = {
    "temperature_2m": "degree_Celsius",
    "relative_humidity_2m": "percent",
    "wind_u_10m": "m s-1",
    "wind_v_10m": "m s-1",
    "precipitation_surface": "kg m-2 s-1",
}
TEMPERATURE = "temperature_2m"
INTERPRETATION = {
    "us_aqi": "us_aqi",
    "temperature_2m": "temperature_2m",
    "precipitation": "hourly_water_equivalent_mm",
    "rain_probability": "hourly_liquid_rain_probability_ge_0.1_mm",
    "relative_humidity_2m": "relative_humidity_2m",
    "uv_index": "preceding_hour_uv_index",
    "wind_speed_10m": "wind_speed_10m",
    "wind_direction_10m": "wind_direction_10m_from",
}


@dataclass(frozen=True)
class Feed:
    product: str
    version: str
    grid: tuple[float, float]
    interpretation: str
    timing: str = "identified_cycle"


@dataclass(frozen=True)
class Run:
    feed: Feed
    initialization: datetime
    received: datetime
    evidence: str
    values: Mapping[int, float | None]
    sha256: str


@dataclass(frozen=True)
class ReceivedProjection:
    """An observed issue-hour projection whose provider run is unknown."""

    feed: Feed
    issue: datetime
    received: datetime
    values: Mapping[int, float | None]
    sha256: str


@dataclass(frozen=True)
class ForecastOrigin:
    issue: datetime
    cutoff: datetime
    runs: Mapping[str, list[Run | ReceivedProjection]]


def gfs_feed(output):
    return Feed(
        GFS_PRODUCT["id"],
        GFS_PRODUCT["version"],
        (GFS_POINT["latitude"], GFS_POINT["longitude"]),
        INTERPRETATION[output],
    )


def checked_instant(value):
    if value.utcoffset() != timedelta(0):
        raise ValueError("expected an explicit UTC instant")
    return value


def compatible_run(runs, feed, issue, cutoff, lag):
    candidates = {}
    for run in runs:
        if run.feed != feed:
            continue
        if not isinstance(run, Run):
            raise ValueError("identified-cycle feed requires a forecast run")
        if not fullmatch(r"[a-f0-9]{64}", run.sha256):
            raise ValueError("expected the matching forecast artifact digest")
        initialized = checked_instant(run.initialization)
        received = checked_instant(run.received)
        if initialized != utc_hour(initialized) or received < initialized or initialized > issue:
            continue
        if run.evidence in VERIFIED:
            available = received
        elif run.evidence == "archived_run" and lag is not None:
            available = initialized + lag
        else:
            continue
        if available <= cutoff:
            rank = (initialized, available)
            if rank in candidates and candidates[rank] != run:
                raise ValueError("conflicting feed revisions at the same availability")
            candidates[rank] = run
    return candidates[max(candidates)] if candidates else None


def compatible_projection(projections, feed, issue, cutoff):
    versions = {}
    for sample in projections:
        if sample.feed != feed:
            continue
        if not isinstance(sample, ReceivedProjection) or not fullmatch(
            r"[a-f0-9]{64}", sample.sha256
        ):
            raise ValueError("received projection requires an immutable capture identity")
        received = checked_instant(sample.received)
        if sample.issue != issue or not issue <= received <= cutoff:
            continue
        if received in versions and versions[received] != sample:
            raise ValueError("conflicting projections at the same receipt time")
        versions[received] = sample
    return versions[max(versions)] if versions else None


def read_cams_aqi_projection(raw, receipt):
    """Bind one complete hourly CAMS projection to its actual prospective receipt."""
    source = urlsplit(receipt["url"])
    query = parse_qs(source.query, strict_parsing=True)
    received = timestamp(receipt["received_at_utc"])
    requested = timestamp(receipt["requested_at_utc"])
    issue = utc_hour(received)
    digest = sha256(raw).hexdigest()
    if (
        (source.scheme, source.netloc, source.path, source.fragment)
        != ("https", "air-quality-api.open-meteo.com", "/v1/air-quality", "")
        or query.get("domains") != ["cams_global"]
        or query.get("latitude") != ["31.5204"]
        or query.get("longitude") != ["74.3587"]
        or query.get("timezone") != ["GMT"]
        or receipt["requested_domain"] != "cams_global"
        or receipt["bytes"] != len(raw)
        or receipt["sha256"] != digest
        or not issue <= requested <= received
    ):
        raise ValueError("CAMS projection differs from its pinned source or receipt")
    payload = json.loads(raw)
    grid = (payload["latitude"], payload["longitude"])
    times = [(issue + step * HOUR).strftime("%Y-%m-%dT%H:%M") for step in range(25)]
    values = payload["hourly"]["us_aqi"]
    if (
        grid != (31.5, 74.40001)
        or payload["utc_offset_seconds"] != 0
        or payload["hourly_units"]["us_aqi"] != "USAQI"
        or payload["hourly"]["time"] != times
        or len(values) != len(times)
        or any(bounded_value("us_aqi", value) is None for value in values)
    ):
        raise ValueError("CAMS projection requires the pinned UTC window, grid, scale and values")
    feed = Feed("open_meteo_cams_global", "hourly_us_aqi_v1", grid, "us_aqi", "received_projection")
    return ReceivedProjection(feed, issue, received, dict(enumerate(values)), digest)


def read_captured_uv_and_aqi(raw, expected_sha256):
    """Extract the interval-bound GFS UV and modeled CAMS AQI from one verified capture."""
    from atmosiq.ingestion.operational import read_issue
    from atmosiq.mlops import restore_capture

    digest = sha256(raw).hexdigest()
    if digest != expected_sha256 or not 0 < len(raw) <= 1024 * 1024:
        raise ValueError("captured projection differs from its approved bytes or size")
    bundle = json.loads(raw)
    slot = timestamp(bundle["issue"]["issue_hour_utc"])
    cutoff = timestamp(bundle["issue"]["issued_at_utc"])
    if canonical(bundle) != raw or slot != utc_hour(slot) or utc_hour(cutoff) != slot:
        raise ValueError("captured projection requires its exact issue and cutoff")
    with TemporaryDirectory() as work:
        marker = restore_capture(Path(work), slot, bundle)
        _, sources = read_issue(marker)
    product_fields = {
        "gfs_live": ("gfs_seamless", "uv_index", "hourly_uv_index_v1"),
        "cams_live": ("cams_global", "us_aqi", "hourly_us_aqi_v1"),
    }
    runs = {}
    for source in sources:
        product, output, contract = product_fields[source["source"]]
        metadata = source["provenance"]
        acquired = timestamp(source["available_at_utc"])
        if metadata["model"] != product or not slot <= acquired <= cutoff:
            raise ValueError(
                "captured projection has a different source or becomes available later"
            )
        grid = (metadata["grid_latitude"], metadata["grid_longitude"])
        feed = Feed(
            f"open_meteo_{product}", contract, grid, INTERPRETATION[output], "received_projection"
        )
        values = {}
        for row in source["records"]:
            valid = timestamp(row["timestamp_utc"])
            lead = (valid - slot) // HOUR
            if valid == utc_hour(valid) and lead in HORIZONS:
                if lead in values or bounded_value(output, row[output]) is None:
                    raise ValueError("captured projection has duplicate or invalid values")
                values[lead] = row[output]
        if set(values) != set(HORIZONS):
            raise ValueError("captured projection does not cover all 24 valid hours")
        runs[output] = [ReceivedProjection(feed, slot, cutoff, values, digest)]
    if set(runs) != {"uv_index", "us_aqi"}:
        raise ValueError("expected the exact two captured projection sources")
    return ForecastOrigin(slot, cutoff, runs)


def read_native_icon_rain_probability(raw, receipt):
    """Derive an uncalibrated liquid-rain event frequency from all native EPS members."""
    model = "dwd_icon_global_eps"
    source = urlsplit(receipt["url"])
    query = parse_qs(source.query, strict_parsing=True)
    received = timestamp(receipt["actual_received_at_utc"])
    requested = timestamp(receipt["requested_at_utc"])
    slot = utc_hour(received)
    digest = sha256(raw).hexdigest()
    if (
        (source.scheme, source.netloc, source.path, source.fragment)
        != ("https", "ensemble-api.open-meteo.com", "/v1/ensemble", "")
        or query.get("models") != [model]
        or query.get("hourly") != ["rain"]
        or query.get("temporal_resolution") != ["native"]
        or query.get("latitude") != ["31.5204"]
        or query.get("longitude") != ["74.3587"]
        or query.get("timezone") != ["GMT"]
        or not slot <= requested <= received
        or not 0 < len(raw) == receipt["bytes"] <= 128 * 1024
        or digest != receipt["sha256"]
    ):
        raise ValueError("ensemble rain input differs from its pinned native source or receipt")
    payload = json.loads(raw)
    grid = (payload["latitude"], payload["longitude"])
    times, series, units = payload["hourly"]["time"], payload["hourly"], payload["hourly_units"]
    hour = slot.strftime("%Y-%m-%dT%H:%M")
    start = times.index(hour) if hour in times else len(times)
    expected = [(slot + step * HOUR).strftime("%Y-%m-%dT%H:%M") for step in range(25)]
    members = ("rain", *(f"rain_member{index:02d}" for index in range(1, 40)))
    if (
        grid != (31.536259, 74.428444)
        or payload["utc_offset_seconds"] != 0
        or times != sorted(set(times))
        or times[start : start + 25] != expected
        or set(series) != {"time", *members}
        or any(units[member] != "mm" or len(series[member]) != len(times) for member in members)
    ):
        raise ValueError("ensemble rain requires all 40 members on a native hourly UTC window")
    values = {}
    for lead in HORIZONS:
        amounts = [series[member][start + lead] for member in members]
        if any(
            type(value) not in (int, float) or not isfinite(value) or value < 0 for value in amounts
        ):
            raise ValueError("ensemble rain contains missing or invalid liquid depths")
        values[lead] = sum(value >= RAIN_EVENT_MM for value in amounts) / len(members)
    feed = Feed(
        f"open_meteo_{model}",
        "native_hourly_liquid_rain_v1",
        grid,
        INTERPRETATION[RAIN],
        "received_projection",
    )
    return ReceivedProjection(feed, slot, received, values, digest)


def observed(output, labels, source, valid, cutoff):
    label = labels.get((output, valid))
    if (
        not isinstance(label, Label)
        or label.source != source
        or not label.usable(cutoff)
        or label.available_at < valid
        or valid > cutoff
    ):
        return None
    return label_value(output, label)


def comparison_rows(
    issue,
    cutoff,
    split,
    label_cutoff,
    feeds,
    runs,
    labels,
    label_sources,
    *,
    archive_lag=None,
    outputs=None,
):
    """Emit all eight outputs with explicit strict or assumed availability."""
    for instant in (issue, cutoff, split.start, split.end, label_cutoff):
        checked_instant(instant)
    if issue != utc_hour(issue) or not issue <= cutoff < issue + HOUR:
        raise ValueError("issue and input cutoff must share one UTC hour")
    if not split.start <= issue < split.end:
        raise ValueError("issue is outside the chronological partition")
    outputs = set(OUTPUTS) if outputs is None else set(outputs)
    if (
        not outputs
        or not outputs <= OUTPUTS.keys()
        or feeds.keys() != outputs
        or label_sources.keys() != outputs
        or set(runs) - outputs
    ):
        raise ValueError("expected explicit input and target bindings for every requested output")
    if archive_lag is not None and not timedelta(0) < archive_lag <= timedelta(days=1):
        raise ValueError("assumed archive delay must be positive and at most a day")
    track = "assumed_archive" if archive_lag is not None else "verified"
    rows = []
    for output in OUTPUTS:
        if output not in outputs:
            continue
        feed = feeds[output]
        if feed.interpretation != INTERPRETATION[output]:
            raise ValueError(f"incompatible output semantics for {output}")
        available = runs.get(output, ())
        if feed.timing == "received_projection":
            run = (
                compatible_projection(available, feed, issue, cutoff)
                if archive_lag is None
                else None
            )
        elif feed.timing == "identified_cycle":
            run = compatible_run(available, feed, issue, cutoff, archive_lag)
        else:
            raise ValueError("unsupported provider timing contract")
        initialized = run.initialization if isinstance(run, Run) else None
        for horizon in HORIZONS:
            valid = issue + horizon * HOUR
            if valid >= split.end:
                break
            lead = (valid - initialized) // HOUR if initialized is not None else None
            provider = (
                run.values.get(lead if lead is not None else horizon) if run is not None else None
            )
            if provider is not None and bounded_value(output, provider) is None:
                raise ValueError(f"invalid compatible provider value for {output}")
            target = observed(output, labels, label_sources[output], valid, label_cutoff)
            rows.append(
                {
                    "output": output,
                    "issue": issue,
                    "valid": valid,
                    "horizon": horizon,
                    "model_lead": lead,
                    "provider": provider,
                    "same_hour_persistence": observed(
                        output, labels, label_sources[output], valid - 24 * HOUR, cutoff
                    ),
                    "target": target,
                    "label_source": label_sources[output],
                    "target_available_at": labels[output, valid].available_at
                    if target is not None
                    else None,
                    "track": track,
                    "forecast_feed": run.feed if run is not None else None,
                    "forecast_initialization": initialized,
                    "forecast_received_at": run.received if run is not None else None,
                    "forecast_sha256": run.sha256 if run is not None else None,
                }
            )
    return rows


def qualification_cohort(
    origins: list[ForecastOrigin],
    splits: tuple[Split, ...],
    label_cutoff: datetime,
    feeds,
    labels,
    label_sources,
):
    """Admit only verified, whole-horizon origins into a declared chronological plan."""
    checked_instant(label_cutoff)
    if tuple(split.name for split in splits) != PARTITIONS or any(
        edge != utc_hour(checked_instant(edge))
        for split in splits
        for edge in (split.start, split.end)
    ):
        raise ValueError("expected the operational partitions with exact UTC boundaries")
    if any(split.end <= split.start for split in splits) or any(
        old.end > new.start for old, new in zip(splits, splits[1:])
    ):
        raise ValueError("operational partitions must be chronological and disjoint")
    rows = []
    excluded = {}
    seen = set()
    final_horizon = max(HORIZONS) * HOUR
    for origin in sorted(origins, key=lambda item: checked_instant(item.issue)):
        issue = origin.issue
        cutoff = checked_instant(origin.cutoff)
        if issue != utc_hour(issue) or not issue <= cutoff < issue + HOUR:
            raise ValueError("issue and input cutoff must share one UTC hour")
        if issue in seen:
            raise ValueError("duplicate operational issue")
        seen.add(issue)
        split = next((part for part in splits if part.start <= issue < part.end), None)
        if split is None:
            excluded[issue] = "outside_partitions"
            continue
        if issue + final_horizon >= split.end:
            excluded[issue] = "horizon_crosses_partition"
            continue
        # The comparison may mature after its final valid time. Earlier stages must
        # freeze available labels before the next stage can influence decisions.
        limit = label_cutoff if split.name == "comparison" else min(label_cutoff, split.end)
        admitted = comparison_rows(
            issue, cutoff, split, limit, feeds, origin.runs, labels, label_sources
        )
        rows.extend({**row, "partition": split.name} for row in admitted)
    return rows, excluded


def compare_operational_baselines(rows, *, candidates=None):
    """Score the baselines and optional frozen candidates on the same verified keys."""
    candidates = {} if candidates is None else candidates
    if any(output not in OUTPUTS or model.output != output for output, model in candidates.items()):
        raise ValueError("candidate output differs from the requested comparison")
    by_cell = {(output, horizon): {} for output in OUTPUTS for horizon in HORIZONS}
    providers = {}
    targets = {}
    for row in rows:
        if row["partition"] != "comparison":
            continue
        if row["track"] != "verified":
            raise ValueError("verified operational comparison cannot include assumed availability")
        key = ForecastKey(checked_instant(row["issue"]), row["output"], row["horizon"])
        cell = by_cell[key.output, key.horizon]
        if checked_instant(row["valid"]) != key.valid_time or key in cell:
            raise ValueError("inconsistent or duplicate operational comparison key")
        feed = row["forecast_feed"]
        if row["provider"] is not None and not isinstance(feed, Feed):
            raise ValueError("issued forecast requires its source identity")
        if feed is not None and (
            not isinstance(feed, Feed)
            or feed.interpretation != INTERPRETATION[key.output]
            or providers.setdefault(key.output, feed) != feed
        ):
            raise ValueError("operational comparison mixes forecast sources or semantics")
        target_source = row["label_source"]
        if not target_source or targets.setdefault(key.output, target_source) != target_source:
            raise ValueError("operational comparison mixes target sources")
        cell[key] = row

    result = {}
    for output in OUTPUTS:
        horizons = {}
        for horizon in HORIZONS:
            cell = by_cell[output, horizon]
            predictions = {
                "issued_provider": {key: row["provider"] for key, row in cell.items()},
                "same_hour_persistence": {
                    key: row["same_hour_persistence"] for key, row in cell.items()
                },
            }
            if output in candidates:
                predictions["persistence_blend"] = {
                    key: candidates[output].predict(row) for key, row in cell.items()
                }
            horizons[horizon] = evaluate_group(
                output,
                horizon,
                {key: row["target"] for key, row in cell.items()},
                predictions,
                scientific=True,
            )
        result[output] = {"horizons": horizons, "summary": scientific_summary(horizons)}
    return result


def blend_value(key, provider, persistence, weight):
    """Combine a source-matched forecast and causal same-hour persistence."""
    if provider is None or persistence is None:
        return None
    if key.output == DIRECTION:
        if weight == 1:
            return provider % 360
        arc = angular_error(provider, persistence)
        # Opposite bearings have no preferred interpolation arc.
        return (persistence + weight * arc) % 360 if abs(arc) != 180 else persistence % 360
    value = (1 - weight) * persistence + weight * provider
    return constrain_uv(value, key.valid_time) if key.output == "uv_index" else value


@dataclass(frozen=True)
class PersistenceBlend:
    output: str
    feed: Feed
    label_source: str
    frozen_at: datetime
    weights: tuple[float, ...]
    fit_counts: tuple[int, ...]

    def predict(self, row):
        key = blend_key(row, self.output, self.feed, self.label_source)
        if key.issue_hour < self.frozen_at:
            raise ValueError("operational prediction precedes the fit freeze")
        provider, persistence = blend_inputs(row, self.output)
        return blend_value(key, provider, persistence, self.weights[key.horizon - 1])


def blend_key(row, output, feed, label_source):
    if (
        row["output"] != output
        or row["track"] != "verified"
        or row["label_source"] != label_source
        or (row["forecast_feed"] is not None and row["forecast_feed"] != feed)
        or (row["provider"] is not None and row["forecast_feed"] != feed)
    ):
        raise ValueError("blend requires verified data from the pinned forecast and label sources")
    key = ForecastKey(checked_instant(row["issue"]), output, row["horizon"])
    if checked_instant(row["valid"]) != key.valid_time:
        raise ValueError("blend requires a consistent valid time")
    return key


def blend_inputs(row, output):
    values = (row["provider"], row["same_hour_persistence"])
    if any(value is not None and bounded_value(output, value) is None for value in values):
        raise ValueError("blend input is outside the output domain")
    if output == RAIN and values[1] not in (None, 0, 1):
        raise ValueError("rain persistence requires previous liquid rain occurrence")
    return values


def select_blend_weight(output, samples):
    """Fit the fixed weight grid using the existing output-specific study loss."""
    targets = [target for _, target, _, _ in samples]
    weights = (0.0, 0.25, 0.5, 0.75, 1.0)
    return min(
        weights,
        key=lambda weight: selection_loss(
            output,
            targets,
            [
                blend_value(key, provider, persistence, weight)
                for key, _, provider, persistence in samples
            ],
        ),
    )


def fit_persistence_blend(rows, *, output, feed, label_source, frozen_at, minimum_origins):
    """Fit all horizons in one output using only mature, cutoff-eligible pairs."""
    checked_instant(frozen_at)
    if (
        output not in OUTPUTS
        or feed.interpretation != INTERPRETATION[output]
        or not label_source
        or type(minimum_origins) is not int
        or minimum_origins < 2
    ):
        raise ValueError("declare sources and minimum fit coverage for an operational output")
    phase = "calibration" if output == RAIN else "fit"
    cells = {horizon: [] for horizon in HORIZONS}
    seen = set()
    for row in rows:
        if row["output"] != output:
            continue
        if row["partition"] != phase:
            raise ValueError(f"{output} blend requires rows from the {phase} partition")
        key = blend_key(row, output, feed, label_source)
        if key in seen:
            raise ValueError("duplicate blend fit key")
        seen.add(key)
        provider, persistence = blend_inputs(row, output)
        target = row["target"]
        if target is None or provider is None or persistence is None:
            continue
        available = row["target_available_at"]
        if available is None or not key.valid_time <= checked_instant(available) <= frozen_at:
            raise ValueError("blend fit target is outside the fit freeze")
        if bounded_value(output, target) is None or (output == RAIN and target not in (0, 1)):
            raise ValueError("blend fit target is outside the output domain")
        cells[key.horizon].append((key, target, provider, persistence))
    counts = tuple(len(cells[horizon]) for horizon in HORIZONS)
    if min(counts) < minimum_origins:
        raise ValueError("insufficient common fit origins at one or more horizons")
    if output in (RAIN, "precipitation") and any(
        len({target > 0 for _, target, _, _ in samples}) != 2 for samples in cells.values()
    ):
        raise ValueError(
            "precipitation and rain fitting require wet and dry targets at every horizon"
        )
    weights = tuple(select_blend_weight(output, cells[horizon]) for horizon in HORIZONS)
    return PersistenceBlend(output, feed, label_source, frozen_at, weights, counts)


@dataclass(frozen=True)
class TemperatureCorrection:
    """Fit-only median residual by horizon for the pinned GFS temperature feed."""

    frozen_at: datetime
    offsets: tuple[float, ...]
    fit_counts: tuple[int, ...]

    def predict(self, row):
        if (
            row["output"] != TEMPERATURE
            or row["track"] != "verified"
            or row["forecast_feed"] != gfs_feed(TEMPERATURE)
            or checked_instant(row["issue"]) < self.frozen_at
        ):
            raise ValueError(
                "temperature prediction requires the pinned source after the fit freeze"
            )
        key = ForecastKey(row["issue"], TEMPERATURE, row["horizon"])
        if checked_instant(row["valid"]) != key.valid_time:
            raise ValueError("temperature prediction has an inconsistent valid time")
        provider = bounded_value(TEMPERATURE, row["provider"])
        if provider is None:
            return None
        return bounded_value(TEMPERATURE, provider + self.offsets[key.horizon - 1])


def fit_temperature_correction(rows, *, frozen_at, minimum_origins):
    """Fit a separate candidate from verified temperature fit rows only."""
    checked_instant(frozen_at)
    if type(minimum_origins) is not int or minimum_origins < 2:
        raise ValueError("declare the minimum distinct fit origins per horizon")
    cells = {horizon: [] for horizon in HORIZONS}
    seen = set()
    for row in rows:
        if row["output"] != TEMPERATURE:
            continue
        if row["partition"] != "fit" or row["track"] != "verified":
            raise ValueError("temperature fitting requires verified fit rows only")
        key = ForecastKey(checked_instant(row["issue"]), TEMPERATURE, row["horizon"])
        if key in seen or checked_instant(row["valid"]) != key.valid_time:
            raise ValueError("duplicate or inconsistent temperature fit key")
        seen.add(key)
        provider = bounded_value(TEMPERATURE, row["provider"])
        target = bounded_value(TEMPERATURE, row["target"])
        if provider is None or target is None:
            continue
        available = row["target_available_at"]
        if (
            row["forecast_feed"] != gfs_feed(TEMPERATURE)
            or available is None
            or not key.valid_time <= checked_instant(available) <= frozen_at
        ):
            raise ValueError("temperature fit source or label cutoff is incompatible")
        cells[key.horizon].append(target - provider)
    counts = tuple(len(cells[horizon]) for horizon in HORIZONS)
    if min(counts) < minimum_origins:
        raise ValueError("insufficient verified fit origins at one or more temperature horizons")
    return TemperatureCorrection(
        frozen_at, tuple(median(cells[horizon]) for horizon in HORIZONS), counts
    )


def wind_vector(east, north):
    """Convert collocated 10 m components from m/s to km/h and meteorological bearing."""
    if any(type(value) not in (int, float) or not isfinite(value) for value in (east, north)):
        raise ValueError("wind components must be finite")
    speed = 3.6 * hypot(east, north)
    direction = degrees(atan2(-east, -north)) % 360 if speed >= CALM_WIND_LIMIT else None
    return speed, direction


def hourly_accumulation(previous, current, *, same_run, same_window):
    """Difference cumulative water amounts only across a verified common window."""
    if not (same_run and same_window):
        return None
    if any(type(value) not in (int, float) or not isfinite(value) for value in (previous, current)):
        raise ValueError("accumulation must be finite")
    if previous < 0 or current < previous:
        raise ValueError("negative increment or accumulation reset")
    return current - previous


def hourly_depth(rate, start, end, *, interval_verified):
    """Convert a verified one-hour mean water flux in kg m-2 s-1 to mm."""
    if not interval_verified or checked_instant(end) - checked_instant(start) != HOUR:
        return None
    if type(rate) not in (int, float) or not isfinite(rate) or rate < 0:
        raise ValueError("precipitation rate must be finite and nonnegative")
    depth = rate * HOUR.total_seconds()
    if not isfinite(depth):
        raise ValueError("precipitation depth is not finite")
    return depth


def read_gfs_point(raw, received, expected_sha256):
    """Decode the pinned Lahore point product into receipt-bound provider runs."""
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("GFS response differs from its acquisition receipt")
    [result] = json.loads(raw)["results"]
    return decode_gfs_result(result, received, digest, evidence="receipt")


def decode_gfs_result(result, received, digest, *, evidence):
    """Decode a source result already bound to its verified bytes by the caller."""
    checked_instant(received)
    point = result["point"]
    if (
        result["dataProduct"] != GFS_PRODUCT
        or point["requested"] != GFS_POINT
        or point["selected"] != {**GFS_POINT, "grid": GFS_GRID}
        or point["method"] != "nearest"
    ):
        raise ValueError("GFS product, version or point selection differs from the Lahore contract")
    if any(
        result["variables"].get(field, {}).get("unit") != unit for field, unit in GFS_UNITS.items()
    ):
        raise ValueError("GFS variable units differ from the Lahore contract")

    runs = {}
    seen = set()
    for forecast in result["forecasts"]:
        initial = checked_instant(datetime.fromisoformat(forecast["initTime"]))
        leads = forecast["leadTimeHours"]
        if initial != utc_hour(initial) or initial > received or initial in seen:
            raise ValueError("invalid or repeated GFS initialization")
        seen.add(initial)
        if (
            not leads
            or any(
                type(lead) not in (int, float) or not (0 <= lead <= 384) or lead != int(lead)
                for lead in leads
            )
            or leads != sorted(set(leads))
        ):
            raise ValueError("GFS leads must be increasing distinct integer hours")
        valid = [checked_instant(datetime.fromisoformat(value)) for value in forecast["validTimes"]]
        if valid != [initial + lead * HOUR for lead in leads]:
            raise ValueError("GFS valid times differ from initialization plus lead")
        data = forecast["data"]
        winds = [
            (None, None) if east is None or north is None else wind_vector(east, north)
            for east, north in zip(data["wind_u_10m"], data["wind_v_10m"], strict=True)
        ]
        precipitation = [
            None
            if rate is None
            else hourly_depth(rate, hour - HOUR, hour, interval_verified=1 <= lead <= 120)
            for rate, hour, lead in zip(data["precipitation_surface"], valid, leads, strict=True)
        ]
        columns = {
            "temperature_2m": data["temperature_2m"],
            "relative_humidity_2m": data["relative_humidity_2m"],
            "wind_speed_10m": [speed for speed, _ in winds],
            "wind_direction_10m": [direction for _, direction in winds],
            "precipitation": precipitation,
        }
        for output, values in columns.items():
            if any(value is not None and bounded_value(output, value) is None for value in values):
                raise ValueError(f"invalid GFS value for {output}")
            by_lead = dict(zip(map(int, leads), values, strict=True))
            runs.setdefault(output, []).append(
                Run(gfs_feed(output), initial, received, evidence, by_lead, digest)
            )
    return runs
