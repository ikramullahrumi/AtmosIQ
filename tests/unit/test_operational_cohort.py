import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest

from atmosiq.operational_cohort import (
    GFS_UNITS,
    INTERPRETATION,
    Feed,
    ForecastOrigin,
    Run,
    compare_operational_baselines,
    comparison_rows,
    fit_persistence_blend,
    fit_temperature_correction,
    gfs_feed,
    hourly_accumulation,
    hourly_depth,
    qualification_cohort,
    read_cams_aqi_projection,
    read_captured_uv_and_aqi,
    read_gfs_point,
    read_native_icon_rain_probability,
    wind_vector,
)
from atmosiq.publication import canonical
from atmosiq.targets import OUTPUTS, Label, Split

ISSUE = datetime(2024, 1, 15, 12, tzinfo=UTC)
HOUR = timedelta(hours=1)
SPLIT = Split("example", ISSUE - 12 * HOUR, ISSUE + 25 * HOUR)
FEEDS = {
    name: Feed(
        "cams_global" if name == "us_aqi" else "noaa-gfs",
        "fixture",
        (31.5, 74.5),
        INTERPRETATION[name],
    )
    for name in OUTPUTS
}
SOURCES = {name: "gauge" if name == "rain_probability" else "station" for name in OUTPUTS}
VALUES = dict(zip(OUTPUTS, (70, 18, 0.1, 0.2, 40, 1, 5, 90), strict=True))
RUNS = {
    name: (Run(FEEDS[name], ISSUE - 6 * HOUR, ISSUE - HOUR, "receipt", {7: value}, "a" * 64),)
    for name, value in VALUES.items()
}


def rows(runs=RUNS, labels=None, split=SPLIT, lag=None, feeds=FEEDS):
    return comparison_rows(
        ISSUE, ISSUE, split, ISSUE + 27 * HOUR, feeds, runs, labels or {}, SOURCES, archive_lag=lag
    )


def test_coherent_provider_rows_cover_all_outputs_and_horizons():
    result = rows()
    assert len(result) == 192
    assert {row["output"]: row["provider"] for row in result if row["horizon"] == 1} == VALUES
    assert all(row["provider"] is None for row in result if row["horizon"] > 1)


def test_archive_delay_stays_out_of_verified_track():
    source = RUNS["temperature_2m"][0]
    archive = replace(source, received=ISSUE + 100 * HOUR, evidence="archived_run")
    sample = {"temperature_2m": (archive,)}
    assert all(row["provider"] is None for row in rows(sample))
    assert all(row["provider"] is None for row in rows(sample, lag=7 * HOUR))
    result = rows(sample, lag=6 * HOUR)
    assert {row["track"] for row in result} == {"assumed_archive"}
    assert [row["provider"] for row in result if row["provider"] is not None] == [18]


def test_wrong_product_and_future_revision_cannot_change_same_issue():
    source = RUNS["temperature_2m"][0]
    other = replace(source, feed=replace(source.feed, product="era5"))
    late = replace(source, received=ISSUE + HOUR, values={7: 50})
    assert rows({**RUNS, "temperature_2m": (source, other, late)}) == rows()


def test_rain_uses_mature_event_and_causal_persistence_labels():
    previous = ("rain_probability", ISSUE - 23 * HOUR)
    target = ("rain_probability", ISSUE + HOUR)
    labels = {
        previous: Label(0, "gauge", "observation", "measured", ISSUE + HOUR),
        target: Label(1, "gauge", "observation", "measured", ISSUE + 2 * HOUR),
    }
    (row,) = [
        row for row in rows(labels=labels) if row["output"] == target[0] and row["horizon"] == 1
    ]
    assert row["target"] == 1 and row["same_hour_persistence"] is None
    assert row["provider"] == 0.2
    assert all(row["horizon"] <= 2 for row in rows(split=replace(SPLIT, end=ISSUE + 3 * HOUR)))


def test_mismatched_rain_semantics_and_target_source_are_rejected():
    output = "rain_probability"
    total_rain = replace(FEEDS[output], interpretation="total_precipitation_probability")
    with pytest.raises(ValueError, match="incompatible output semantics"):
        rows(feeds={**FEEDS, output: total_rain})
    wrong = Label(1, "other_gauge", "observation", "measured", ISSUE + 2 * HOUR)
    assert all(item["target"] is None for item in rows(labels={(output, ISSUE + HOUR): wrong}))
    original = RUNS["temperature_2m"][0]
    with pytest.raises(ValueError, match="artifact digest"):
        rows({"temperature_2m": (replace(original, sha256="unknown"),)})


def test_same_time_revision_conflict_stops_admission():
    original = RUNS["temperature_2m"][0]
    with pytest.raises(ValueError, match="conflicting feed revisions"):
        rows({"temperature_2m": (original, replace(original, values={7: 22}))})


def cams_response():
    result = {
        "latitude": 31.5,
        "longitude": 74.40001,
        "utc_offset_seconds": 0,
        "hourly_units": {"us_aqi": "USAQI"},
        "hourly": {
            "time": [(ISSUE + step * HOUR).strftime("%Y-%m-%dT%H:%M") for step in range(25)],
            "us_aqi": list(range(25)),
        },
    }
    raw = json.dumps(result).encode()
    return raw, {
        "url": "https://air-quality-api.open-meteo.com/v1/air-quality?"
        "latitude=31.5204&longitude=74.3587&domains=cams_global&timezone=GMT",
        "requested_domain": "cams_global",
        "requested_at_utc": ISSUE.isoformat(),
        "received_at_utc": (ISSUE + timedelta(seconds=1)).isoformat(),
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
    }


def test_received_cams_projection_preserves_cutoff_without_fabricating_a_cycle():
    raw, receipt = cams_response()
    projection = read_cams_aqi_projection(raw, receipt)
    feeds = {**FEEDS, "us_aqi": projection.feed}
    runs = {"us_aqi": (projection,)}
    before = comparison_rows(ISSUE, ISSUE, SPLIT, ISSUE, feeds, runs, {}, SOURCES)
    assert all(row["provider"] is None for row in before)
    current = comparison_rows(ISSUE, projection.received, SPLIT, ISSUE, feeds, runs, {}, SOURCES)
    aqi = [row for row in current if row["output"] == "us_aqi"]
    assert [row["provider"] for row in aqi] == list(range(1, 25))
    assert all(row["forecast_initialization"] is None and row["model_lead"] is None for row in aqi)
    assert all(row["target"] is None for row in aqi)
    assumed = comparison_rows(
        ISSUE, projection.received, SPLIT, ISSUE, feeds, runs, {}, SOURCES, archive_lag=HOUR
    )
    assert all(row["provider"] is None for row in assumed)


def test_received_cams_projection_rejects_relabeling_and_scale_changes():
    raw, receipt = cams_response()
    with pytest.raises(ValueError, match="pinned source"):
        read_cams_aqi_projection(raw, {**receipt, "requested_domain": "auto"})
    with pytest.raises(ValueError, match="pinned source"):
        read_cams_aqi_projection(raw + b" ", receipt)
    delayed = {
        **receipt,
        "received_at_utc": (ISSUE + HOUR).isoformat(),
        "requested_at_utc": (ISSUE + HOUR).isoformat(),
    }
    with pytest.raises(ValueError, match="pinned UTC window"):
        read_cams_aqi_projection(raw, delayed)
    result = json.loads(raw)
    result["hourly_units"]["us_aqi"] = "EU AQI"
    changed = json.dumps(result).encode()
    new_receipt = {**receipt, "bytes": len(changed), "sha256": sha256(changed).hexdigest()}
    with pytest.raises(ValueError, match="pinned UTC window"):
        read_cams_aqi_projection(changed, new_receipt)


def test_captured_uv_and_aqi_preserve_source_projection_and_cutoff(monkeypatch):
    from atmosiq import mlops
    from atmosiq.ingestion import operational

    cutoff = ISSUE + timedelta(minutes=5)
    raw = canonical(
        {"issue": {"issue_hour_utc": ISSUE.isoformat(), "issued_at_utc": cutoff.isoformat()}}
    )
    sha = sha256(raw).hexdigest()
    sources = [
        {
            "source": source,
            "available_at_utc": (ISSUE + timedelta(minutes=4)).isoformat(),
            "provenance": {"model": model, "grid_latitude": 31.5, "grid_longitude": 74.4},
            "records": [
                {"timestamp_utc": (ISSUE + lead * HOUR).isoformat(), output: float(lead % 4)}
                for lead in range(1, 25)
            ],
        }
        for source, model, output in (
            ("gfs_live", "gfs_seamless", "uv_index"),
            ("cams_live", "cams_global", "us_aqi"),
        )
    ]
    monkeypatch.setattr(mlops, "restore_capture", lambda root, _slot, _bundle: root / "issue.json")
    monkeypatch.setattr(operational, "read_issue", lambda _: ({}, sources))
    origin = read_captured_uv_and_aqi(raw, sha)
    feeds = {**FEEDS, **{output: values[0].feed for output, values in origin.runs.items()}}
    before = comparison_rows(
        ISSUE, cutoff - timedelta(microseconds=1), SPLIT, cutoff, feeds, origin.runs, {}, SOURCES
    )
    assert all(row["provider"] is None for row in before)
    accepted = comparison_rows(ISSUE, cutoff, SPLIT, cutoff, feeds, origin.runs, {}, SOURCES)
    selected = [row for row in accepted if row["provider"] is not None]
    assert len(selected) == 48 and all(row["target"] is None for row in selected)
    assert all(row["forecast_initialization"] is None for row in selected)
    sources[0]["records"].append(sources[0]["records"][0])
    with pytest.raises(ValueError, match="duplicate or invalid"):
        read_captured_uv_and_aqi(raw, sha)


def test_native_icon_rain_probability_counts_only_liquid_member_events():
    members = ("rain", *(f"rain_member{index:02d}" for index in range(1, 40)))
    data = {
        "time": [(ISSUE + lead * HOUR).strftime("%Y-%m-%dT%H:%M") for lead in range(25)],
        **{member: [0.0] * 25 for member in members},
    }
    data["rain"][1] = 0.1
    data["rain_member17"][1] = 0.11
    data["rain_member18"][1] = 0.099
    payload = {
        "latitude": 31.536259,
        "longitude": 74.428444,
        "utc_offset_seconds": 0,
        "hourly": data,
        "hourly_units": dict.fromkeys(members, "mm"),
    }
    url = (
        "https://ensemble-api.open-meteo.com/v1/ensemble?models=dwd_icon_global_eps&hourly=rain"
        "&temporal_resolution=native&latitude=31.5204&longitude=74.3587&timezone=GMT"
    )

    def read(value, request_url=url):
        raw = canonical(value)
        return read_native_icon_rain_probability(
            raw,
            {
                "url": request_url,
                "requested_at_utc": ISSUE.isoformat(),
                "actual_received_at_utc": (ISSUE + timedelta(seconds=30)).isoformat(),
                "bytes": len(raw),
                "sha256": sha256(raw).hexdigest(),
            },
        )

    projection = read(payload)
    assert projection.values[1] == pytest.approx(0.05)
    assert len(projection.values) == 24 and projection.values[24] == 0
    with pytest.raises(ValueError, match="pinned native source"):
        read(payload, url.replace("native", "hourly"))
    payload["hourly"]["rain_member05"][1] = None
    with pytest.raises(ValueError, match="missing or invalid"):
        read(payload)


def test_wind_and_precipitation_conversions():
    assert wind_vector(0, -1) == (3.6, 0.0)
    assert wind_vector(0, 0) == (0, None)
    assert hourly_accumulation(1, 3, same_run=True, same_window=True) == 2
    assert hourly_accumulation(3, 1, same_run=False, same_window=True) is None
    with pytest.raises(ValueError, match="reset"):
        hourly_accumulation(3, 1, same_run=True, same_window=True)


def test_hourly_flux_requires_a_verified_one_hour_interval():
    assert hourly_depth(0.001, ISSUE - HOUR, ISSUE, interval_verified=True) == pytest.approx(3.6)
    assert hourly_depth(0.001, ISSUE - HOUR, ISSUE, interval_verified=False) is None
    assert hourly_depth(0.001, ISSUE - 3 * HOUR, ISSUE, interval_verified=True) is None


@pytest.fixture
def gfs_point():
    initialization = ISSUE - 6 * HOUR
    return {
        "results": [
            {
                "dataProduct": {"id": "noaa-gfs-forecast", "version": "0.2.7"},
                "variables": {field: {"unit": unit} for field, unit in GFS_UNITS.items()},
                "point": {
                    "requested": {"latitude": 31.5, "longitude": 74.5},
                    "selected": {
                        "latitude": 31.5,
                        "longitude": 74.5,
                        "grid": {"latitudeIndex": 234, "longitudeIndex": 1018},
                    },
                    "method": "nearest",
                },
                "forecasts": [
                    {
                        "initTime": initialization.isoformat(),
                        "leadTimeHours": [7.0, 8.0, 123.0],
                        "validTimes": [
                            (initialization + lead * HOUR).isoformat() for lead in (7, 8, 123)
                        ],
                        "data": {
                            "temperature_2m": [18, 19, 20],
                            "relative_humidity_2m": [40, 45, 50],
                            "wind_u_10m": [0, None, 0],
                            "wind_v_10m": [-1, -2, 0],
                            "precipitation_surface": [0.001, None, 0.001],
                            "categorical_rain_surface": [1, 0, 1],
                        },
                    }
                ],
            }
        ]
    }


def decode(document):
    raw = json.dumps(document).encode()
    return read_gfs_point(raw, ISSUE, sha256(raw).hexdigest())


def test_gfs_point_binds_the_receipt_and_derives_only_supported_outputs(gfs_point):
    runs = decode(gfs_point)
    assert set(runs) == {
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
        "precipitation",
    }
    assert runs["temperature_2m"][0].received == ISSUE
    assert runs["temperature_2m"][0].values == {7: 18, 8: 19, 123: 20}
    assert runs["wind_speed_10m"][0].values == {7: 3.6, 8: None, 123: 0}
    assert runs["wind_direction_10m"][0].values == {7: 0, 8: None, 123: None}
    assert runs["precipitation"][0].values == {7: pytest.approx(3.6), 8: None, 123: None}
    with pytest.raises(ValueError, match="acquisition receipt"):
        read_gfs_point(json.dumps(gfs_point).encode(), ISSUE, "0" * 64)


@pytest.mark.parametrize("binding", ["product", "version", "cell", "grid", "interpolation"])
def test_gfs_point_rejects_foreign_source_metadata(gfs_point, binding):
    [result] = gfs_point["results"]
    changes = {
        "product": (result["dataProduct"], "id", "era5"),
        "version": (result["dataProduct"], "version", "0.2.8"),
        "cell": (result["point"]["selected"], "latitude", 31.75),
        "grid": (result["point"]["selected"]["grid"], "latitudeIndex", 233),
        "interpolation": (result["point"], "method", "bilinear"),
    }
    container, field, value = changes[binding]
    container[field] = value
    with pytest.raises(ValueError, match="Lahore contract"):
        decode(gfs_point)


def test_gfs_point_rejects_invalid_time_and_field_axes(gfs_point):
    [forecast] = gfs_point["results"][0]["forecasts"]
    forecast["leadTimeHours"][1] = 7
    with pytest.raises(ValueError, match="increasing distinct"):
        decode(gfs_point)
    forecast["leadTimeHours"][1] = 8
    correct_time = forecast["validTimes"][0]
    forecast["validTimes"][0] = forecast["validTimes"][1]
    with pytest.raises(ValueError, match="initialization plus lead"):
        decode(gfs_point)
    forecast["validTimes"][0] = correct_time
    forecast["data"]["temperature_2m"].pop()
    with pytest.raises(ValueError, match="shorter"):
        decode(gfs_point)


def test_gfs_point_rejects_unit_drift(gfs_point):
    gfs_point["results"][0]["variables"]["temperature_2m"]["unit"] = "kelvin"
    with pytest.raises(ValueError, match="GFS variable units"):
        decode(gfs_point)


def gate_splits():
    return (
        Split("fit", ISSUE - 3 * HOUR, ISSUE + 25 * HOUR),
        Split("calibration", ISSUE + 25 * HOUR, ISSUE + 55 * HOUR),
        Split("selection", ISSUE + 55 * HOUR, ISSUE + 85 * HOUR),
        Split("comparison", ISSUE + 85 * HOUR, ISSUE + 118 * HOUR),
    )


def test_operational_qualification_embargo_and_label_maturity():
    field = "temperature_2m"
    late_fit = Label(19, "station", "observation", "measured", ISSUE + 26 * HOUR)
    common = ISSUE + 90 * HOUR
    comparison = Label(21, "station", "observation", "measured", ISSUE + 119 * HOUR)
    tape = (
        ForecastOrigin(ISSUE, ISSUE, RUNS),
        ForecastOrigin(ISSUE + HOUR, ISSUE + HOUR, RUNS),
        ForecastOrigin(common, common, RUNS),
    )
    admitted, excluded = qualification_cohort(
        list(tape),
        gate_splits(),
        ISSUE + 120 * HOUR,
        FEEDS,
        {(field, ISSUE + HOUR): late_fit, (field, common + HOUR): comparison},
        SOURCES,
    )
    assert excluded == {ISSUE + HOUR: "horizon_crosses_partition"}
    assert len(admitted) == 384
    by_stage = {
        row["partition"]: row["target"]
        for row in admitted
        if row["output"] == field and row["horizon"] == 1
    }
    assert by_stage == {"fit": None, "comparison": 21}


def test_operational_qualification_rejects_overlaps_and_duplicate_origins():
    first = ForecastOrigin(ISSUE, ISSUE, RUNS)
    split = gate_splits()
    with pytest.raises(ValueError, match="duplicate operational issue"):
        qualification_cohort([first, first], split, ISSUE + HOUR, FEEDS, {}, SOURCES)
    overlapping = (split[0], replace(split[1], start=ISSUE + 24 * HOUR), *split[2:])
    with pytest.raises(ValueError, match="chronological and disjoint"):
        qualification_cohort([first], overlapping, ISSUE + HOUR, FEEDS, {}, SOURCES)


def comparison_row(issue, *, stage="comparison", provider=22.0, persistence=19.0):
    return {
        "issue": issue,
        "valid": issue + 24 * HOUR,
        "output": "temperature_2m",
        "horizon": 24,
        "partition": stage,
        "track": "verified",
        "target": 20.0,
        "label_source": "opla",
        "forecast_feed": gfs_feed("temperature_2m"),
        "provider": provider,
        "same_hour_persistence": persistence,
    }


def test_operational_baselines_share_mature_keys_and_expose_missing_outputs():
    report = compare_operational_baselines(
        [
            comparison_row(ISSUE),
            comparison_row(ISSUE + 24 * HOUR, provider=50.0, persistence=None),
            comparison_row(ISSUE + 48 * HOUR, stage="fit", provider=0.0, persistence=0.0),
        ]
    )
    lead = report["temperature_2m"]["summary"]["plus_24_hours"]
    assert lead["eligible_targets"] == 2
    assert lead["models"]["issued_provider"]["count"] == 2
    assert lead["paired"]["issued_provider"]["count"] == 1
    assert lead["paired"]["issued_provider"]["scores"]["rmse"] == 2
    assert lead["paired"]["same_hour_persistence"]["scores"]["rmse"] == 1
    assert lead["paired"]["issued_provider"]["scores"]["r2"] is None
    assert sum(report[name]["horizons"][24]["expected_keys"] for name in OUTPUTS) == 2
    assert report["us_aqi"]["summary"]["plus_24_hours"]["paired"]["issued_provider"]["count"] == 0
    assert all(len(report[name]["horizons"]) == 24 for name in OUTPUTS)


def test_operational_baselines_reject_unverified_misaligned_and_duplicate_rows():
    row = comparison_row(ISSUE)
    with pytest.raises(ValueError, match="assumed availability"):
        compare_operational_baselines([{**row, "track": "assumed_archive"}])
    with pytest.raises(ValueError, match="inconsistent or duplicate"):
        compare_operational_baselines([{**row, "valid": ISSUE + 23 * HOUR}])
    with pytest.raises(ValueError, match="inconsistent or duplicate"):
        compare_operational_baselines([row, row])


def test_operational_baselines_reject_mixed_sources_with_identical_output_keys():
    row = comparison_row(ISSUE)
    later = comparison_row(ISSUE + 24 * HOUR)
    revision = replace(row["forecast_feed"], version="different")
    with pytest.raises(ValueError, match="forecast sources"):
        compare_operational_baselines([row, {**later, "forecast_feed": revision}])
    with pytest.raises(ValueError, match="target sources"):
        compare_operational_baselines([row, {**later, "label_source": "gridded_proxy"}])
    with pytest.raises(ValueError, match="source identity"):
        compare_operational_baselines([{**row, "forecast_feed": None}])


def temperature_fit_rows():
    return [
        {
            **comparison_row(issue, stage="fit", provider=17.0 + horizon / 24),
            "horizon": horizon,
            "valid": issue + horizon * HOUR,
            "target_available_at": issue + (horizon + 1) * HOUR,
            "forecast_feed": gfs_feed("temperature_2m"),
        }
        for issue in (ISSUE, ISSUE + 32 * HOUR, ISSUE + 64 * HOUR)
        for horizon in range(1, 25)
    ]


def test_temperature_correction_fits_each_horizon_and_rejects_other_sources():
    training = temperature_fit_rows()
    frozen = ISSUE + 90 * HOUR
    fitted = fit_temperature_correction(training, frozen_at=frozen, minimum_origins=3)
    assert fitted.fit_counts == (3,) * 24
    assert fitted.offsets[0] == pytest.approx(3 - 1 / 24)
    assert fitted.offsets[-1] == 2
    probe = {
        **comparison_row(frozen + HOUR, provider=15),
        "forecast_feed": gfs_feed("temperature_2m"),
    }
    assert fitted.predict(probe) == 17
    with pytest.raises(ValueError, match="pinned source"):
        fitted.predict({**probe, "forecast_feed": replace(probe["forecast_feed"], version="other")})
    with pytest.raises(ValueError, match="fit freeze"):
        fitted.predict(training[0])


def test_temperature_correction_fails_closed_on_sparse_or_leaking_fit_rows():
    rows = temperature_fit_rows()
    frozen = ISSUE + 90 * HOUR
    with pytest.raises(ValueError, match="insufficient verified fit origins"):
        fit_temperature_correction(rows[:-1], frozen_at=frozen, minimum_origins=3)
    with pytest.raises(ValueError, match="verified fit rows"):
        fit_temperature_correction(
            [{**rows[0], "partition": "comparison"}], frozen_at=frozen, minimum_origins=3
        )
    with pytest.raises(ValueError, match="label cutoff"):
        fit_temperature_correction(
            [{**rows[0], "target_available_at": frozen + HOUR}], frozen_at=frozen, minimum_origins=3
        )
    with pytest.raises(ValueError, match="duplicate"):
        fit_temperature_correction([rows[0], rows[0]], frozen_at=frozen, minimum_origins=3)


def blend_rows(output):
    provider, persistence, target = {
        "us_aqi": (80, 60, 70),
        "temperature_2m": (22, 18, 20),
        "precipitation": (4, 0, 2),
        "rain_probability": (0.75, 0, 1),
        "relative_humidity_2m": (60, 40, 50),
        "uv_index": (4, 2, 3),
        "wind_speed_10m": (16, 8, 12),
        "wind_direction_10m": (10, 350, 0),
    }[output]
    result = []
    for day in range(2):
        issue = ISSUE + day * 24 * HOUR
        for horizon in range(1, 25):
            row = {
                **comparison_row(
                    issue,
                    stage="calibration" if output == "rain_probability" else "fit",
                    provider=provider,
                    persistence=persistence,
                ),
                "horizon": horizon,
                "valid": issue + horizon * HOUR,
                "output": output,
                "target": target,
                "target_available_at": issue + (horizon + 1) * HOUR,
                "forecast_feed": FEEDS[output],
                "label_source": SOURCES[output],
            }
            if day == 1 and output == "rain_probability":
                row.update(provider=0.25, same_hour_persistence=1, target=0)
            if day == 1 and output == "precipitation":
                row.update(provider=0, target=0)
            result.append(row)
    return result


def fit_blend(training, output):
    return fit_persistence_blend(
        training,
        output=output,
        feed=FEEDS[output],
        label_source=SOURCES[output],
        frozen_at=ISSUE + 60 * HOUR,
        minimum_origins=2,
    )


@pytest.mark.parametrize("output", OUTPUTS)
def test_blend_fits_all_24_horizons_from_source_bound_pairs(output):
    training = blend_rows(output)
    model = fit_blend(training, output)
    assert model == fit_blend(list(reversed(training)), output)
    assert model.fit_counts == (2,) * 24
    if output == "rain_probability":
        assert model.weights == (1,) * 24
    elif output != "uv_index":
        assert model.weights == (0.5,) * 24
    valid = ISSUE + 72 * HOUR
    probe = {**training[-1], "issue": valid, "valid": valid + 24 * HOUR}
    result = model.predict(probe)
    assert result is not None
    assert model.predict({**probe, "same_hour_persistence": None}) is None


def test_blend_night_and_opposite_bearings():
    night = ISSUE + 57 * HOUR
    uv = fit_blend(blend_rows("uv_index"), "uv_index")
    row = {**blend_rows("uv_index")[-1], "issue": night + 24 * HOUR, "valid": night + 48 * HOUR}
    assert uv.predict(row) == 0
    wind = fit_blend(blend_rows("wind_direction_10m"), "wind_direction_10m")
    row = {
        **blend_rows("wind_direction_10m")[-1],
        "issue": night + 24 * HOUR,
        "valid": night + 48 * HOUR,
        "same_hour_persistence": 350,
        "provider": 170,
    }
    assert wind.predict(row) == 350


def test_blend_refuses_mixed_source_leaking_and_insufficient_keys():
    output = "temperature_2m"
    training = blend_rows(output)
    row = training[0]
    for change, error in (
        ({"partition": "comparison"}, "fit partition"),
        ({"track": "assumed_archive"}, "pinned forecast"),
        ({"label_source": "other_station"}, "pinned forecast"),
        ({"target_available_at": ISSUE + 61 * HOUR}, "fit freeze"),
    ):
        with pytest.raises(ValueError, match=error):
            fit_blend([{**row, **change}, *training[1:]], output)
    with pytest.raises(ValueError, match="duplicate"):
        fit_blend([row, *training], output)
    with pytest.raises(ValueError, match="insufficient common fit"):
        fit_blend(training[:-1], output)


def test_rain_blend_rejects_missing_events_and_nonbinary_observations():
    training = blend_rows("rain_probability")
    with pytest.raises(ValueError, match="wet and dry"):
        fit_blend([{**row, "target": 1} for row in training], "rain_probability")
    with pytest.raises(ValueError, match="previous liquid rain occurrence"):
        fit_blend(
            [{**training[0], "same_hour_persistence": 0.4}, *training[1:]],
            "rain_probability",
        )


def test_blend_and_both_baselines_use_the_same_later_keys():
    output = "temperature_2m"
    training = blend_rows(output)
    fit = fit_blend(training, output)
    start = ISSUE + 80 * HOUR
    evaluation = {
        **training[-1],
        "partition": "comparison",
        "issue": start,
        "valid": start + 24 * HOUR,
        "target_available_at": start + 25 * HOUR,
    }
    later = {
        **evaluation,
        "issue": start + 24 * HOUR,
        "valid": start + 48 * HOUR,
        "target_available_at": start + 49 * HOUR,
        "provider": 25,
        "same_hour_persistence": None,
    }
    report = compare_operational_baselines(
        [*training, evaluation, later], candidates={output: fit}
    )[output]["summary"]["plus_24_hours"]
    assert report["models"]["issued_provider"]["count"] == 2
    assert {scores["count"] for scores in report["paired"].values()} == {1}
    assert report["paired"]["persistence_blend"]["scores"]["mae"] == 0
