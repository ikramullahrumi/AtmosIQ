from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from atmosiq.feature_store import (
    FEATURES,
    RAW,
    checked_rows,
    feature_record,
    hosted_smoke,
    publish_sample,
)
from atmosiq.features import Record, feature_row
from atmosiq.ingestion.operational import HOUR
from atmosiq.targets import SPLITS, Label, historical_labels, target_rows

ISSUE = datetime(2026, 5, 31, 20, tzinfo=UTC)


def reading(field, value, valid, **changes):
    record = Record(
        field,
        value,
        valid,
        "station",
        "observation",
        acquired_at=valid,
        available_at=valid,
        evidence="acquisition",
        evidence_ref="local capture",
    )
    return replace(record, **changes)


def test_availability_cutoffs_and_future_runs():
    earlier = ISSUE - HOUR
    later = ISSUE + HOUR
    initial = reading("temperature_2m", 20, earlier)
    assert initial.eligibility(ISSUE, "verified") == "verified"
    assert replace(initial, available_at=later).eligibility(ISSUE, "verified") is None
    assert replace(initial, published_issue_at=later).eligibility(ISSUE, "verified") is None
    assert replace(initial, acquired_at=later).eligibility(ISSUE, "verified") is None
    assert replace(initial, available_at=None).eligibility(ISSUE, "verified") is None
    assert replace(initial, evidence="unresolved").eligibility(ISSUE, "verified") is None
    assert replace(initial, provider_run=later).eligibility(ISSUE, "verified") is None
    assumption = replace(initial, evidence="assumption", evidence_ref="documented lag")
    assert assumption.eligibility(ISSUE, "verified") is None
    assert assumption.eligibility(ISSUE, "assumed") == "assumed"
    assert initial.eligibility(ISSUE, "retrospective") is None
    archived = replace(initial, kind="archived_forecast", evidence="publication")
    assert archived.eligibility(ISSUE, "verified") is None
    assert replace(archived, provider_run=earlier).eligibility(ISSUE, "verified") == "verified"
    assert replace(initial, valid_at=later).eligibility(ISSUE, "verified") is None


def test_features_use_exact_lags_full_trailing_windows_and_lahore_clock():
    rows = [reading("temperature_2m", 40 - lag, ISSUE - lag * HOUR) for lag in range(25)]
    features = feature_row(rows, ISSUE, ISSUE)["features"]
    assert features["temperature_2m_lag_1h"] == 39
    assert features["temperature_2m_lag_3h"] == 37
    assert features["temperature_2m_lag_24h"] == 16
    assert features["temperature_2m_rolling_6h_mean"] == 37.5
    assert features["temperature_2m_rolling_24h_mean"] == 28.5
    assert features["temperature_2m_change_1h"] == 1
    assert (features["hour"], features["day"], features["month"]) == (1, 1, 6)
    assert features["daily_sin"] == pytest.approx(0.258819, rel=1e-5)


def test_causal_imputation_distinguishes_a_gap_from_zero_and_reports_age():
    rows = [
        reading("temperature_2m", 20, ISSUE - 2 * HOUR),
        reading("relative_humidity_2m", 30, ISSUE - 3 * HOUR),
        reading("rain", 0, ISSUE),
        reading("precipitation", 1, ISSUE - HOUR),
        reading("us_aqi", 99, ISSUE - HOUR),
        reading("uv_index", 1, ISSUE - HOUR),
    ]
    result = feature_row(rows, ISSUE, ISSUE)["features"]
    assert result["temperature_2m"] == 20
    assert result["temperature_2m_age_hours"] == 2
    assert result["temperature_2m_imputed"] and result["temperature_2m_missing"]
    assert result["temperature_2m_rolling_6h_mean"] is None
    assert result["rain"] == 0 and not result["rain_missing"]
    for field in ("relative_humidity_2m", "precipitation", "us_aqi", "uv_index"):
        assert result[field] is None and result[f"{field}_missing"]


def test_circular_wind_and_feature_invariance_under_late_revisions():
    rows = [
        reading(field, value, ISSUE - lag * HOUR)
        for lag in range(6)
        for field, value in (("wind_direction_10m", 359 if lag % 2 else 1), ("wind_speed_10m", 5))
    ]
    features = feature_row(rows, ISSUE, ISSUE)
    mean = features["features"]["wind_direction_10m_rolling_6h_mean"]
    assert min(mean, 360 - mean) == pytest.approx(0, abs=1e-9)
    assert features["features"]["wind_direction_10m_change_1h"] == 2
    revised = reading(
        "wind_direction_10m", 180, ISSUE - HOUR, acquired_at=ISSUE + HOUR, available_at=ISSUE + HOUR
    )
    future = reading("wind_speed_10m", 50, ISSUE + HOUR)
    assert feature_row([*rows, revised, future], ISSUE, ISSUE) == features
    later = ISSUE + timedelta(minutes=1)
    calm = replace(rows[1], value=0, acquired_at=later, available_at=later)
    assert feature_row([*rows, calm], ISSUE, later)["features"]["wind_direction_10m"] is None


def test_target_semantics_and_all_horizons_keep_split_boundaries_sealed():
    hour = SPLITS[0].end - 2 * HOUR
    valid = hour + HOUR
    fields = {
        "us_aqi": 100,
        "temperature_2m": 20,
        "precipitation": 2.0,
        "rain": 0.05,
        "relative_humidity_2m": 50,
        "uv_index": None,
        "wind_speed_10m": 5,
        "wind_direction_10m": 360,
        "precipitation_probability": 90,
    }
    snapshot = {
        "records": [{"timestamp_utc": valid.isoformat(), **fields}],
        "field_sources": dict.fromkeys(fields, "era5_weather"),
        "source_provenance": {"era5_weather": [{"record_type": "reanalysis"}]},
    }
    labels = historical_labels(snapshot)
    labels[SPLITS[0].end] = {
        "temperature_2m": Label(99, "station", "observation", "measured", SPLITS[0].end)
    }
    rows = list(target_rows(hour, SPLITS[0], labels))
    assert len(rows) == 192
    assert {row["horizon_hours"] for row in rows} == set(range(1, 25))
    first = {row["output"]: row for row in rows if row["horizon_hours"] == 1}
    assert first["precipitation"]["candidate_value"] == 2
    assert first["rain_probability"]["candidate_value"] == 0
    assert first["wind_direction_10m"]["candidate_value"] == 0
    snapshot["records"][0]["wind_speed_10m"] = 0
    assert historical_labels(snapshot)[valid]["wind_direction_10m"].value is None
    assert first["uv_index"]["status"] == "missing"
    assert first["temperature_2m"]["target_value"] is None
    assert all(
        row["status"] == "split_boundary" and row["candidate_value"] is None
        for row in rows
        if row["horizon_hours"] >= 2
    )


def test_target_availability_excludes_late_and_impossibly_early_labels():
    hour, valid = ISSUE, ISSUE + HOUR
    split = SPLITS[0]
    for available, expected in (
        (valid, "usable"),
        (hour, "unavailable"),
        (split.end + HOUR, "unavailable"),
        (None, "unavailable"),
    ):
        labels = {valid: {"us_aqi": Label(100, "station", "observation", "measured", available)}}
        row = next(target_rows(hour, split, labels))
        assert row["status"] == expected
        assert row["target_value"] == (100 if expected == "usable" else None)
    labels = {valid: {"rain_probability": Label(90, "station", "observation", "measured", valid)}}
    rain = next(
        row for row in target_rows(hour, split, labels) if row["output"] == "rain_probability"
    )
    assert rain["status"] == "invalid" and rain["candidate_value"] is None


def test_feature_store_schema_keys_and_optional_hosted_credentials(monkeypatch):
    row = feature_record(feature_row([], ISSUE, ISSUE))
    assert len(checked_rows(FEATURES, [row, row])) == 1
    assert FEATURES.event_time == "issued_at" and RAW.event_time == "valid_time"
    assert FEATURES.version == RAW.version == 1
    with pytest.raises(ValueError, match="conflicting primary key"):
        checked_rows(FEATURES, [row, {**row, "hour": 3}])
    with pytest.raises(ValueError, match="schema"):
        checked_rows(FEATURES, [{**row, "unknown": 1}])
    with pytest.raises(ValueError, match="timezone"):
        checked_rows(FEATURES, [{**row, "issued_at": "2026-05-31T20:00:00"}])
    monkeypatch.delenv("HOPSWORKS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="HOPSWORKS_API_KEY and HOPSWORKS_PROJECT"):
        hosted_smoke([], [])


@pytest.mark.parametrize(("verify_repeat", "writes"), [(False, 1), (True, 2)])
def test_feature_store_uses_verified_upserts_and_point_in_time_readback(verify_repeat, writes):
    class Frame:
        def __init__(self, rows):
            self.rows = rows

        def __getitem__(self, columns):
            return Frame([{column: row[column] for column in columns} for row in self.rows])

        def to_dict(self, *, orient):
            assert orient == "records"
            return [dict(row) for row in self.rows]

    class Store:
        def __init__(self):
            self.rows = {}
            self.writes = 0
            self.outside = []

        def get_or_create_feature_group(self, **options):
            assert not options["online_enabled"] and options["event_time"] == "issued_at"
            assert options["primary_key"] == list(FEATURES.primary_key)
            return self

        def insert(self, frame, *, operation, write_options):
            assert operation == "upsert" and write_options["wait_for_job"]
            for row in frame.rows:
                self.rows[tuple(row[key] for key in FEATURES.primary_key)] = row
            self.writes += 1

        def read(self, *, start_time, end_time):
            assert start_time < end_time
            return Frame(
                [
                    row
                    for row in (*self.rows.values(), *self.outside)
                    if start_time <= row["issued_at"] < end_time
                ]
            )

    store = Store()
    row = feature_record(feature_row([], ISSUE, ISSUE))
    older = feature_record(feature_row([], ISSUE - HOUR, ISSUE - HOUR))
    store.outside = [checked_rows(FEATURES, [older])[0]]
    result = publish_sample(
        store,
        FEATURES,
        [row, row],
        lambda rows, columns: Frame(rows),
        verify_repeat=verify_repeat,
    )
    assert result["sample_keys"] == 1 and result["verified_upserts"] == writes
    assert store.writes == writes
    assert store.read(start_time=ISSUE - HOUR, end_time=ISSUE).rows == store.outside
    assert len(store.read(start_time=ISSUE, end_time=ISSUE + HOUR).rows) == 1
    store.outside = checked_rows(FEATURES, [row])
    with pytest.raises(ValueError, match="duplicate or altered"):
        publish_sample(store, FEATURES, [row], lambda rows, columns: Frame(rows))


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"hour": "afternoon"}, "integer"),
        ({"hour": True}, "integer"),
        ({"track": None}, "non-null string"),
        ({"hour": 24}, "calendar"),
        ({"uv_index": float("nan")}, "float"),
        ({"relative_humidity_2m": 110}, "outside physical bounds"),
        ({"temperature_2m_rolling_6h_count": 7}, "rolling counts"),
        ({"temperature_2m_age_hours": 3}, "invalid age"),
    ),
)
def test_engineered_feature_schema_rejects_invalid_payloads(changes, message):
    row = feature_record(feature_row([], ISSUE, ISSUE))
    assert checked_rows(FEATURES, [row])[0]["uv_index"] is None
    with pytest.raises(ValueError, match=message):
        checked_rows(FEATURES, [{**row, **changes}])
