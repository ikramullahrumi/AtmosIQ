import csv
import gzip
import json
import sys
from datetime import UTC, datetime
from time import monotonic
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch
from test_lstm import ACQUIRED, FIXTURE, archive_fixture

from atmosiq import final_evaluation as final
from atmosiq import final_run, lstm_report, model_cost
from atmosiq.baselines import issue_hours, proxy_targets
from atmosiq.forest_features import feature_schema
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.lstm import ForecastLSTM
from atmosiq.lstm_data import build_history, fit_preprocessing
from atmosiq.protocol import PROTOCOL
from atmosiq.time import HOUR, utc_key


class Climate:
    def predict(self, key):
        values = {
            "uv_index": 0.0,
            "rain_probability": 0.5,
            "wind_direction_10m": 1.0,
            "precipitation": 0.5,
        }
        return values.get(key.output, 5.0), "fixture"


def test_final_partition_keys_and_purge():
    count = final.expected_keys(PROTOCOL.test)
    assert PROTOCOL.test.start == datetime(2026, 9, 1, tzinfo=UTC)
    assert PROTOCOL.test.end == datetime(2026, 12, 1, tzinfo=UTC)
    assert count["1"] == 2183 and count["24"] == 2160
    assert final.EXPECTED_KEYS == len(final.PORTFOLIO) * sum(count.values()) == 416928
    for horizon in range(1, 25):
        origins = list(issue_hours(PROTOCOL.test, horizon))
        assert origins[0] == PROTOCOL.test.start
        assert origins[-1] + horizon * HOUR == PROTOCOL.test.end - HOUR


def test_preregistration_checks_pins_and_rejects_portfolio_changes(tmp_path, monkeypatch):
    comparison = tmp_path / "comparison"
    comparison.mkdir()
    archive = {
        "dataset_sha256": final.ARCHIVE_SHA256,
        "legacy_manifest_sha256": final.ACQUISITION_SHA256,
    }
    manifest = {
        "id": final.COMPARISON_ID,
        "final_test": "sealed",
        "archive": archive,
        "partitions": PROTOCOL.config()["splits"],
        "physical_policy": {},
        "metrics": {},
        "generations": {name: {"id": identity} for name, identity in final.PINS.items()},
    }
    monkeypatch.setattr(final, "verify_comparison", lambda _: manifest)
    decisions = {name: {"recommendation": model} for name, model in final.PORTFOLIO.items()}
    write_snapshot(comparison / "comparison.json", {"decisions": decisions})
    plan = final.make_plan(comparison)
    path = tmp_path / "plan.json"
    write_snapshot(path, plan)
    assert final.verify_plan(path, plan["id"], comparison) == plan
    with pytest.raises(ValueError, match="preregistered"):
        final.verify_plan(path, "wrong", comparison)
    write_snapshot(path, {**plan, "limits": {**plan["limits"], "seconds": 5}})
    with pytest.raises(ValueError, match="preregistered"):
        final.verify_plan(path, plan["id"], comparison)
    write_snapshot(path, plan)
    decisions["uv_index"]["recommendation"] = "persistence"
    write_snapshot(comparison / "comparison.json", {"decisions": decisions})
    with pytest.raises(ValueError, match="frozen portfolio"):
        final.verify_plan(path, plan["id"], comparison)


def test_missing_unseal_cannot_reach_git_plan_or_archive(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("seal bypassed")

    monkeypatch.setattr(final_run, "check_implementation", forbidden)
    monkeypatch.setattr(final_run, "verify_plan", forbidden)
    monkeypatch.setattr(final_run, "run", forbidden)
    monkeypatch.setattr(final_run, "OUTPUT", tmp_path)
    command = ["--approved-commit", "a" * 40, "--plan", "missing.json", "--plan-id", "wrong"]
    assert final_run.main(command) == 1
    assert "remains sealed" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_fixture_replay_is_invariant_to_future_observations(tmp_path, monkeypatch):
    source = archive_fixture()
    original, _ = proxy_targets(source, ACQUIRED, ACQUIRED)
    schema = feature_schema(source)
    models = {
        output: SimpleNamespace(output=output, predict=lambda x: np.nan_to_num(x[:, 0]) ** 2)
        for output in ("us_aqi", "precipitation")
    }
    config = {"uv_deep_night_zero": True}
    forest = {"schema": schema, "models": models, "config": config}
    monkeypatch.setattr(joblib, "load", lambda _: forest)
    monkeypatch.setattr(model_cost, "climate_model", lambda _: Climate())
    stats = fit_preprocessing(build_history(source, original, FIXTURE), FIXTURE.fit)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        net = ForecastLSTM(4).eval()
    calibrator = {"selected": "raw", "slope": 1.0, "intercept": 0.0}
    monkeypatch.setattr(lstm_report, "load_model", lambda _: (net, stats, calibrator))
    start = FIXTURE.state_window.start
    model = {
        "order": [0, 0, 0],
        "state": {
            "mean": [5.0],
            "covariance": [[1.0]],
            "design": [1.0],
            "transition": [[1.0]],
            "process_noise": [[1.0]],
            "observation_variance": 1.0,
            "coefficients": [0.0] * 5,
        },
    }
    write_snapshot(
        tmp_path / "model.json",
        {
            "config": {"state_replay_start_utc": utc_key(start)},
            "models": {"wind_speed_10m": model},
        },
    )
    bundles = {
        name: SimpleNamespace(path=tmp_path, manifest={"config": config}) for name in final.PINS
    }
    issue = FIXTURE.test.start
    _, first = final.replay(source, original, bundles, FIXTURE.test, FIXTURE)
    changed = {
        "records": [dict(row) for row in source["records"]],
        **{key: value for key, value in source.items() if key != "records"},
    }
    for row in changed["records"][-31:]:
        for name in ("us_aqi", "temperature_2m", "precipitation", "rain", "wind_speed_10m"):
            row[name] = 99
    later, _ = proxy_targets(changed, ACQUIRED, ACQUIRED)
    _, second = final.replay(changed, later, bundles, FIXTURE.test, FIXTURE)
    assert first.keys() == second.keys()
    for name, values in first.items():
        assert len(values) == sum(final.expected_keys(FIXTURE.test).values())
        assert all(values[issue, h] == second[name][issue, h] for h in range(1, 25))
    assert first["wind_speed_10m"][issue + HOUR, 1] != second["wind_speed_10m"][issue + HOUR, 1]


def fixture_stage(attempt):
    stage = attempt / "staging"
    stage.mkdir()
    source = archive_fixture()
    proxies, _ = proxy_targets(source, ACQUIRED, ACQUIRED)
    split = FIXTURE.test
    expected = len(final.PORTFOLIO) * sum(final.expected_keys(split).values())
    portfolio = {}
    for output, model in final.PORTFOLIO.items():
        if model != "persistence":
            portfolio[output] = {
                (issue, h): 0.0 if output == "uv_index" else 0.5
                for h in range(1, 25)
                for issue in issue_hours(split, h)
            }
    portfolio["us_aqi"][split.start, 1] = None
    plan = {
        "id": "fixture",
        "portfolio_id": "portfolio",
        "comparison_id": "comparison",
        "generations": {},
        "expected": {"keys": expected},
    }
    write_snapshot(stage / "plan.json", plan)
    with gzip.open(stage / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        scores = final.evaluate(split, Climate(), proxies, proxies, portfolio, csv.writer(stream))
    write_snapshot(stage / "evaluation.json", scores)
    return stage, plan, scores


def test_fixture_scores_and_immutable_publication(tmp_path):
    attempt = final_run.reserve(tmp_path, {"plan_id": "fixture"})
    assert json.loads((attempt / "binding.json").read_bytes()) == {"plan_id": "fixture"}
    stage, plan, scores = fixture_stage(attempt)
    outputs = scores["outputs"]
    temp = outputs["temperature_2m"]
    assert temp["persistence_comparison"] == "identity"
    assert temp["aggregate"]["paired"]["portfolio"] == temp["aggregate"]["paired"]["persistence"]
    aqi = outputs["us_aqi"]["horizons"][1]
    assert aqi["models"]["portfolio"]["missing_predictions"] == 1
    assert aqi["paired"]["climatology"]["count"] == aqi["eligible_targets"] - 1
    assert outputs["rain_probability"]["horizons"][24]["paired_reliability"]["portfolio"]
    assert outputs["precipitation"]["horizons"][24]["paired_balanced_wet_dry_mse"]
    assert scores["physical"]["positive_uv"] == dict.fromkeys(final.MODELS, 0)
    write_snapshot(stage / "execution.json", {"status": "complete"})
    result = tmp_path / "generation"
    identity = final.publish_result(stage, result, plan, split=FIXTURE.test)
    assert final.verify_result(result) == identity
    assert not stage.exists()
    with pytest.raises(FileExistsError, match="already exists"):
        final_run.reserve(tmp_path, {})
    (result / "evaluation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        final.verify_result(result)


@pytest.mark.parametrize(
    ("seconds", "memory", "reason"),
    [
        (0.8, 2 * 1024**3, "deadline"),
        (20, 8 * 1024**2, "memory ceiling"),
    ],
)
def test_interrupted_attempt_is_retained_and_cannot_publish(tmp_path, seconds, memory, reason):
    attempt = final_run.reserve(tmp_path, {"plan_id": "fixture"})
    stage, plan, _ = fixture_stage(attempt)
    command = [sys.executable, "-c", "import time; x = bytearray(33554432); time.sleep(60)"]
    result = final_run.monitor(command, attempt, monotonic(), seconds=seconds, memory_limit=memory)
    assert result["status"] == "incomplete"
    assert result["reason"] == reason
    assert (attempt / "worker.log").is_file()
    assert (attempt / "supervisor.json").is_file()
    write_snapshot(stage / "execution.json", result)
    with pytest.raises(ValueError, match="incomplete evaluation"):
        final.publish_result(stage, tmp_path / "generation", plan, split=FIXTURE.test)
    assert stage.is_dir() and not (tmp_path / "generation").exists()
    with pytest.raises(FileExistsError):
        final_run.reserve(tmp_path, {})
