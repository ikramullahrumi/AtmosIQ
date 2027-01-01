from dataclasses import asdict, replace
from hashlib import sha256
from types import SimpleNamespace

import pytest
from test_mlops import Store, collect_fixture
from test_operational import HOUR_UTC, fixture_fetch

from atmosiq.external_validation import ExternalBinding, compare_live_forecasts
from atmosiq.forecast import Issue, forecast, time_key
from atmosiq.ingestion import operational
from atmosiq.mlops import Worker, key, pipeline
from atmosiq.operational_cohort import INTERPRETATION, Feed, ForecastOrigin, ReceivedProjection
from atmosiq.operational_inference import (
    METRICS,
    MODEL,
    RegistryPin,
    comparison_evidence,
    load_operational_registry,
    operational_plan,
    opla_history,
    prepare_operational_candidate,
    read_opla_observations,
)
from atmosiq.publication import canonical, load
from atmosiq.solar import constrain_uv
from atmosiq.targets import HORIZONS, OUTPUTS, Label, Split
from atmosiq.time import HOUR
from atmosiq.training import PARTITIONS

VALUES = {
    "us_aqi": (80, 60, 70),
    "temperature_2m": (22, 18, 20),
    "precipitation": (4, 0, 2),
    "rain_probability": (0.8, 0, 0.4),
    "relative_humidity_2m": (60, 40, 50),
    "uv_index": (4, 2, 3),
    "wind_speed_10m": (16, 8, 12),
    "wind_direction_10m": (10, 350, 0),
}
FEEDS = {
    output: Feed("fixture-product", "1", (31.5, 74.5), definition, "received_projection")
    for output, definition in INTERPRETATION.items()
}


def age(hours):
    return time_key(HOUR_UTC - hours * HOUR)


def package_fixture():
    comparison = {}
    for output in OUTPUTS:
        score = {"count": 4, MODEL: 0.2, "issued_provider": 0.4, "same_hour_persistence": 1.0}
        if output in ("rain_probability", "precipitation"):
            score["wet_count"] = 2
        comparison[output] = {
            "metric": METRICS[output],
            "horizons": [score.copy() for _ in HORIZONS],
        }
    return {
        "mode": "operational",
        "schema_version": 1,
        "availability": "verified",
        "comparison_sha256": "c" * 64,
        "comparison_start": age(72),
        "comparison_end": age(36),
        "qualified_at": age(24),
        "comparison": comparison,
        "models": {
            name: {
                "feed": asdict(FEEDS[name]),
                "label_source": "fixture-observation",
                "fit_start": age(240),
                "frozen_at": age(96),
                "weights": [0.5] * 24,
                "fit_counts": [3] * 24,
            }
            for name in OUTPUTS
        },
    }


class Registry:
    def __init__(self, pin):
        self.pin = pin
        self.calls = []

    def get_model(self, name, *, version):
        self.calls.append((name, version))
        return SimpleNamespace(name=self.pin.name, version=self.pin.version)


def pinned(package):
    raw = canonical(package)
    return RegistryPin(
        "atmosiq_operational_fixture",
        3,
        len(raw),
        sha256(raw).hexdigest(),
        "c" * 64,
        3,
        4,
    ), raw


def loaded(package=None):
    pin, raw = pinned(package_fixture() if package is None else package)
    lookups = Registry(pin)
    downloads = []

    def download(path, size, digest):
        downloads.append((path, size, digest))
        return raw

    model = load_operational_registry(pin, lookups, download)
    assert lookups.calls == [(pin.name, pin.version)]
    assert downloads == [
        (f"Models/{pin.name}/3/Files/operational-model.json", pin.size, pin.sha256)
    ]
    return model


def sources(issue):
    origin = ForecastOrigin(
        issue.issue,
        issue.cutoff,
        {
            output: [
                ReceivedProjection(
                    FEEDS[output],
                    issue.issue,
                    issue.cutoff,
                    dict.fromkeys(HORIZONS, values[0]),
                    "a" * 64,
                )
            ]
            for output, values in VALUES.items()
        },
    )
    observed = {}
    for output, values in VALUES.items():
        for horizon in HORIZONS:
            valid = issue.issue + (horizon - 24) * HOUR
            checksum = sha256(time_key(valid).encode()).hexdigest()
            observed[output, valid] = (
                Label(values[1], "fixture-observation", "station", "measured", valid),
                checksum,
            )
    return origin, observed


def test_exact_operational_registry_package_runs_through_agents_and_publication(
    tmp_path,
    monkeypatch,
):
    model = loaded()
    store = Store()
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)

    def retrieve_registry(pin):
        assert pin == model.pin and store.features_published == 1
        return model

    monkeypatch.setattr(store, "operational_model", retrieve_registry, raising=False)

    def supplied_inputs(issue):
        _, observed = sources(issue)
        return None, None, observed

    def original_capture(issue, data, digest, *, gfs, ensemble):
        assert sha256(data).hexdigest() == digest and gfs is None and ensemble is None
        assert data == store.files[key(issue.issue, "capture.json")]
        return sources(issue)[0]

    monkeypatch.setattr("atmosiq.operational_inference.read_operational_origin", original_capture)
    result = pipeline(
        store,
        tmp_path / "work",
        HOUR_UTC,
        now=HOUR_UTC + HOUR / 2,
        collect=collect_fixture,
        daily=True,
        operational_pin=model.pin,
        operational_inputs=supplied_inputs,
    )
    assert (result["status"], result["health"], result["keys"]) == ("completed", "healthy", 192)
    snapshot = load(store.files[key(HOUR_UTC, "public.json")])
    rows = snapshot["forecasts"]
    assert {(row["output"], row["horizon"]) for row in rows} == {
        (output, horizon) for output in OUTPUTS for horizon in HORIZONS
    }
    assert all(
        row["model"] == MODEL
        and row["method"] == "trained_model"
        and row["model_version"] == model.pin.sha256
        and row["status"] == "ok"
        for row in rows
    )
    assert {row["value"] for row in rows if row["output"] == "temperature_2m"} == {20}
    assert {row["value"] for row in rows if row["output"] == "wind_direction_10m"} == {0}
    assert {row["value"] for row in rows if row["output"] == "rain_probability"} == {0.4}
    assert {row["value"] for row in rows if row["output"] == "uv_index"} == {0, 3}
    assert len({tuple(row["provenance"]) for row in rows}) == 24
    assert any(event["kind"] == "report" for event in snapshot["activity"])
    assert len(store.markers) == store.features_published == 1


def test_foreign_source_and_future_observation_cannot_produce_a_prediction():
    model = loaded()
    routing = model.pin.routing
    issue = Issue("lahore", HOUR_UTC, HOUR_UTC + HOUR / 2, routing.version)
    origin, observations = sources(issue)
    observations["temperature_2m", HOUR_UTC] = (
        Label(43, "fixture-observation", "station", "measured", issue.cutoff + HOUR),
        "x",
    )
    projection = origin.runs["wind_speed_10m"][0]
    origin.runs["wind_speed_10m"] = [
        replace(projection, received=issue.cutoff + HOUR),
        replace(projection, feed=replace(projection.feed, product="foreign")),
    ]
    rows = forecast(issue, routing, (), model.predictors(issue, origin, observations))
    missing = {(row.output, row.horizon) for row in rows if row.status == "unavailable"}
    assert missing == {("wind_speed_10m", h) for h in HORIZONS} | {("temperature_2m", 24)}
    assert all(
        row.value is None and not row.provenance for row in rows if row.status == "unavailable"
    )
    with pytest.raises(ValueError, match="different forecast origin"):
        model.predictors(issue, replace(origin, cutoff=issue.issue), observations)


def test_readback_cannot_substitute_registry_artifact_or_version():
    pin, raw = pinned(package_fixture())
    with pytest.raises(ValueError, match="checksum"):
        load_operational_registry(pin, Registry(pin), lambda *_: b"x" * len(raw))
    with pytest.raises(ValueError, match="version is absent"):
        load_operational_registry(pin, Registry(replace(pin, version=2)), lambda *_: raw)


def test_locked_store_worker_revalidates_the_exact_registry_bytes_locally(tmp_path, monkeypatch):
    pin, raw = pinned(package_fixture())
    worker = Worker("sdk-python", tmp_path, "Resources/atmosiq-pilot")
    calls = []

    def store_command(command, pin_file, output):
        calls.append(command)
        assert RegistryPin.deserialize(pin_file.read_bytes()) == pin
        output.write_bytes(raw)

    monkeypatch.setattr(worker, "call", store_command)
    assert worker.operational_model(pin).pin == pin
    assert calls == ["operational-registry"]

    def changed(_command, _pin_file, output):
        output.write_bytes(b"x" * len(raw))

    monkeypatch.setattr(worker, "call", changed)
    with pytest.raises(ValueError, match="checksum"):
        worker.operational_model(pin)


def test_operational_plan_accepts_only_reviewed_local_evidence_paths(tmp_path):
    pin, _ = pinned(package_fixture())
    path = tmp_path / "plan.json"
    document = {
        "schema_version": 1,
        "registry": asdict(pin),
        "capture_sha256": "a" * 64,
        "gfs": None,
        "ensemble": None,
        "opla": [],
    }
    path.write_bytes(canonical(document))
    ready, capture, sources = operational_plan(path)
    assert ready == pin and capture == "a" * 64 and sources(None) == (None, None, {})
    document["gfs"] = ["..\\outside.json", "receipt.json"]
    path.write_bytes(canonical(document))
    with pytest.raises(ValueError, match="inside the reviewed operational package"):
        operational_plan(path)


def test_reviewed_package_does_not_replay_an_existing_research_portfolio_issue(
    tmp_path, monkeypatch
):
    pin, _ = pinned(package_fixture())
    store = Store()
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    slot = HOUR_UTC
    now = slot + HOUR / 2
    initial = pipeline(
        store, tmp_path / "original", slot, now=now, collect=collect_fixture, fallback=OUTPUTS
    )
    assert initial["publication"] == "verified"
    capture = sha256(store.files[key(slot, "capture.json")]).hexdigest()

    def unexpected(_issue):
        pytest.fail("an already completed issue must not load a different model or sources")

    expected = {"operational_pin": pin, "operational_inputs": unexpected}
    result = pipeline(
        store, tmp_path / "new", slot, now=now, operational_capture_sha=capture, **expected
    )
    assert result["reason"] == "completion_uses_different_operational_portfolio"
    with pytest.raises(ValueError, match="reviewed operational digest"):
        pipeline(
            store,
            tmp_path / "conflict",
            slot,
            now=now,
            operational_capture_sha="a" * 64,
            **expected,
        )
    assert len(store.issues) == store.features_published == 1


def test_report_uses_shared_mature_keys_and_output_specific_metrics():
    model = loaded()
    forecast_issue = HOUR_UTC - 48 * HOUR
    rows = []
    for index in range(2):
        origin = forecast_issue + index * HOUR
        for output, (provider, persistence, target) in VALUES.items():
            if output == "rain_probability":
                target = index
            if output == "precipitation" and index == 0:
                target = 0
            rows.append(
                {
                    "partition": "comparison",
                    "track": "verified",
                    "issue": origin,
                    "valid": origin + 24 * HOUR,
                    "horizon": 24,
                    "output": output,
                    "forecast_feed": model.models[output].feed,
                    "label_source": "fixture-observation",
                    "target": target,
                    "provider": provider,
                    "same_hour_persistence": persistence,
                }
            )
    full_scores, report = comparison_evidence(rows, model.models)
    assert report["rain_probability"]["metric"] == "brier"
    assert report["rain_probability"]["horizons"][23]["wet_count"] == 1
    assert report["precipitation"]["horizons"][23][MODEL] == 2
    assert report["wind_direction_10m"]["horizons"][23][MODEL] == 0
    assert report["wind_direction_10m"]["horizons"][23]["issued_provider"] == 10
    assert report["temperature_2m"]["horizons"][0]["count"] == 0
    assert report["temperature_2m"]["horizons"][23]["count"] == 2
    assert (
        full_scores["temperature_2m"]["horizons"][24]["paired"]["persistence_blend"]["count"] == 2
    )


def qualification_fixture():
    start = HOUR_UTC - 50 * 24 * HOUR
    spans = 10 * 24 * HOUR
    splits = tuple(
        Split(part, start + index * spans, start + (index + 1) * spans)
        for index, part in enumerate(PARTITIONS)
    )
    origins, labels = [], {}
    for split in splits:
        for index in range(4):
            origin = split.start + index * 48 * HOUR
            received = origin + HOUR / 8
            runs = {}
            for output, (provider, prior, target) in VALUES.items():
                if output == "rain_probability":
                    provider, target = 0.5, index % 2
                    prior = 1 if index == 0 else target
                if output == "precipitation":
                    target = 2 * (index % 2)
                    provider = target + 2
                data = {}
                for horizon in HORIZONS:
                    valid = origin + horizon * HOUR
                    past = valid - 24 * HOUR
                    data[horizon] = provider
                    for instant, value in ((valid, target), (past, prior)):
                        if output == "uv_index":
                            value = constrain_uv(value, instant)
                        labels[output, instant] = Label(
                            value,
                            "fixture-observation",
                            "station",
                            "measured",
                            instant,
                        )
                runs[output] = [ReceivedProjection(FEEDS[output], origin, received, data, "a" * 64)]
            origins.append(ForecastOrigin(origin, received, runs))
    return origins, splits, labels


def test_causal_fit_and_independent_comparison_build_a_loadable_candidate():
    origins, splits, labels = qualification_fixture()
    sources = dict.fromkeys(OUTPUTS, "fixture-observation")
    package, report = prepare_operational_candidate(
        origins,
        splits,
        HOUR_UTC,
        FEEDS,
        labels,
        sources,
        fit_minimum=4,
        comparison_minimum=4,
    )
    assert package is not None, report
    assert all(row["status"] == "candidate_ready" for row in report["outputs"].values())
    assert report["outputs"]["rain_probability"]["fit_partition"] == "calibration"
    assert report["outputs"]["temperature_2m"]["mature_common_counts"] == [4] * 24
    raw = canonical(package)
    pin = RegistryPin(
        "atmosiq_operational_fit_fixture",
        1,
        len(raw),
        sha256(raw).hexdigest(),
        package["comparison_sha256"],
        4,
        4,
    )
    model = load_operational_registry(pin, Registry(pin), lambda *_: raw)
    assert model.models["temperature_2m"].weights == (0.5,) * 24
    assert model.models["rain_probability"].weights == (0.5,) * 24


def test_immature_comparison_target_is_reported_without_a_model_candidate():
    origins, splits, labels = qualification_fixture()
    target = ("temperature_2m", origins[-1].issue + 24 * HOUR)
    labels[target] = replace(labels[target], available_at=HOUR_UTC + HOUR)
    package, report = prepare_operational_candidate(
        origins,
        splits,
        HOUR_UTC,
        FEEDS,
        labels,
        dict.fromkeys(OUTPUTS, "fixture-observation"),
        fit_minimum=4,
        comparison_minimum=4,
    )
    assert package is None
    state = report["outputs"]["temperature_2m"]
    assert state["reason"] == "insufficient_common_keys" and state["mature_common_counts"][-1] == 3
    assert report["outputs"]["wind_speed_10m"]["status"] == "candidate_ready"
    assert "temperature_2m" not in report["comparison"]


def test_reviewed_output_subset_never_labels_other_inputs_as_trained_predictions():
    origins, splits, labels = qualification_fixture()
    subset = ("temperature_2m", "wind_speed_10m")
    package, _ = prepare_operational_candidate(
        origins,
        splits,
        HOUR_UTC,
        FEEDS,
        labels,
        dict.fromkeys(OUTPUTS, "fixture-observation"),
        fit_minimum=4,
        comparison_minimum=4,
        requested_outputs=subset,
    )
    raw = canonical(package)
    pin = RegistryPin(
        "atmosiq_operational_subset",
        1,
        len(raw),
        sha256(raw).hexdigest(),
        package["comparison_sha256"],
        4,
        4,
        outputs=subset,
    )
    model = load_operational_registry(pin, Registry(pin), lambda *_: raw)
    issue = Issue("lahore", HOUR_UTC, HOUR_UTC + HOUR / 2, pin.routing.version)
    origin, observed = sources(issue)
    rows = forecast(issue, pin.routing, (), model.predictors(issue, origin, observed))
    assert len(rows) == 192
    assert {(row.output, row.model) for row in rows if row.status == "ok"} == {
        (output, MODEL) for output in subset
    }
    assert all(
        row.value is None and row.reason == "operational_model_unqualified"
        for row in rows
        if row.output not in subset
    )
    with pytest.raises(ValueError, match="reviewed operational scope"):
        load_operational_registry(
            replace(pin, outputs=tuple(OUTPUTS)), Registry(pin), lambda *_: raw
        )


def station_receipt(rows, offset):
    raw = canonical(rows)
    received = HOUR_UTC + offset
    return raw, {
        "url": "https://aviationweather.gov/api/data/metar?ids=OPLA&format=json&hours=26",
        "http_status": 200,
        "requested_at_utc": time_key(received - HOUR / 3600),
        "actual_received_at_utc": time_key(received),
        "bytes": len(raw),
        "reports": len(rows),
        "sha256": sha256(raw).hexdigest(),
    }


def test_station_history_preserves_first_receipt_and_calm_direction():
    metar = {
        "icaoId": "OPLA",
        "rawOb": "OPLA sample",
        "obsTime": int(HOUR_UTC.timestamp()),
        "temp": 21,
        "wspd": 5,
        "wdir": 360,
    }
    earlier = station_receipt(
        [
            metar,
            {
                **metar,
                "obsTime": int((HOUR_UTC - HOUR).timestamp()),
                "wspd": 0,
            },
        ],
        HOUR / 4,
    )
    newer = station_receipt([{**metar, "temp": 22}], HOUR / 2)
    del newer[1]["reports"]
    labels = opla_history([newer, earlier])
    temperature, checksum = labels["temperature_2m", HOUR_UTC]
    assert temperature.value == 21 and checksum == earlier[1]["sha256"]
    assert not temperature.usable(HOUR_UTC)
    assert temperature.usable(HOUR_UTC + HOUR / 4)
    assert labels["wind_speed_10m", HOUR_UTC][0].value == pytest.approx(9.26)
    assert labels["wind_direction_10m", HOUR_UTC][0].value == 0
    assert ("wind_direction_10m", HOUR_UTC - HOUR) not in labels


def test_station_receipt_rejects_foreign_station_and_conflicting_report():
    report = {
        "icaoId": "OPLA",
        "rawOb": "OPLA sample",
        "obsTime": int(HOUR_UTC.timestamp()),
        "temp": 21,
        "wspd": 5,
        "wdir": "VRB",
    }
    with pytest.raises(ValueError, match="original Lahore Airport"):
        read_opla_observations(*station_receipt([{**report, "icaoId": "OTHER"}], HOUR / 2))
    first = station_receipt([report], HOUR / 2)
    altered = station_receipt([{**report, "temp": 23}], HOUR / 2)
    with pytest.raises(ValueError, match="same availability"):
        opla_history([first, altered])


def test_station_derived_humidity_is_reference_only():
    report = {
        "icaoId": "OPLA",
        "rawOb": "OPLA sample",
        "obsTime": int(HOUR_UTC.timestamp()),
        "temp": 12,
        "dewp": 4,
    }
    raw, receipt = station_receipt([report], HOUR / 2)
    labels = read_opla_observations(raw, receipt, humidity_reference=True)
    humidity, sha = labels["relative_humidity_2m", HOUR_UTC]
    assert humidity.value == pytest.approx(57.98, abs=0.1)
    assert humidity.status == "reference_only" and not humidity.usable(HOUR_UTC + HOUR)
    assert sha == receipt["sha256"]
    assert ("relative_humidity_2m", HOUR_UTC) not in read_opla_observations(raw, receipt)


def test_external_comparison_scores_only_mature_exact_site_and_time_keys(tmp_path, monkeypatch):
    store = Store()
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    result = pipeline(
        store,
        tmp_path / "reference",
        HOUR_UTC,
        now=HOUR_UTC + HOUR / 2,
        collect=collect_fixture,
        fallback=OUTPUTS,
    )
    assert result["publication"] == "verified"
    blob = store.files[key(HOUR_UTC, "public.json")]
    output, nominal = "relative_humidity_2m", HOUR_UTC + HOUR
    site = ExternalBinding("metar_rh", "%", (31.5, 74.4), 25, "reference_only")
    reference = Label(58.0, "metar_rh", "airport_station_derived", "reference_only", nominal)
    labels = {
        (output, nominal): (reference, "a" * 64),
        (output, nominal + HOUR / 2): (reference, "b" * 64),
        (output, nominal + HOUR): (replace(reference, available_at=nominal + 2 * HOUR), "c" * 64),
    }
    report = compare_live_forecasts(
        blob, labels, {output: site}, {"gfs_live": (31.5, 74.4)}, observed_by=nominal + HOUR
    )
    rh = report[output]
    assert [pair["horizon"] for pair in rh["pairs"]] == [1]
    assert rh["mean_signed_error"] == -58
    assert rh["summary"]["paired"]["published"]["scores"]["rmse"]["mean"] == 58
    assert not report["us_aqi"]["pairs"]
    far = compare_live_forecasts(
        blob, labels, {output: site}, {"gfs_live": (70, 74.4)}, observed_by=nominal + HOUR
    )
    assert not far[output]["pairs"]
    with pytest.raises(ValueError, match="compatible reference"):
        compare_live_forecasts(
            blob, labels, {output: replace(site, unit="fraction")}, {}, observed_by=nominal + HOUR
        )


@pytest.mark.parametrize(
    "mutate, error",
    [
        (lambda p: p.update(mode="research_only"), "reviewed operational"),
        (lambda p: p.update(availability="assumed_archive"), "mature verified"),
        (lambda p: p.update(comparison_sha256="d" * 64), "reviewed operational"),
        (lambda p: p["models"]["us_aqi"].update(frozen_at=age(60)), "chronological support"),
        (
            lambda p: p["comparison"]["temperature_2m"]["horizons"][-1].update(count=3),
            "paired comparison",
        ),
        (
            lambda p: p["comparison"]["temperature_2m"]["horizons"][-1].update({MODEL: 0.4}),
            "both baselines",
        ),
        (
            lambda p: p["comparison"]["rain_probability"]["horizons"][0].update(wet_count=0),
            "wet and dry",
        ),
    ],
)
def test_ineligible_package_cannot_select_itself(mutate, error):
    package = package_fixture()
    mutate(package)
    with pytest.raises(ValueError, match=error):
        loaded(package)
