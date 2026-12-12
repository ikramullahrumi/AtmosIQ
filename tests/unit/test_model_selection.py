import json
from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer

from atmosiq import model_selection as selection
from atmosiq.explain import (
    check_comparison,
    explain_sequence,
    tree_components,
    verify_explanations,
)
from atmosiq.ingestion.archive import checksum
from atmosiq.lstm import ForecastLSTM
from atmosiq.lstm_data import FUTURE_COLUMNS, SEQUENCE_COLUMNS
from atmosiq.protocol import VERSION
from atmosiq.random_forest import Forest
from atmosiq.targets import HORIZONS, OUTPUTS
from atmosiq.time import HOUR, utc_key


def comparison_rows():
    values = {
        "us_aqi": (40, 60),
        "temperature_2m": (21, 22),
        "precipitation": (0, 2),
        "rain_probability": (0, 1),
        "relative_humidity_2m": (55, 60),
        "uv_index": (0, 0),
        "wind_speed_10m": (3, 4),
        "wind_direction_10m": (359, 10),
    }
    for output in OUTPUTS:
        for horizon in HORIZONS:
            for index, target in enumerate(values[output]):
                issue = datetime(2026, 7, 2, 12, tzinfo=UTC) + index * HOUR
                row = {
                    "location": "lahore",
                    "output": output,
                    "horizon_hours": str(horizon),
                    "issue_hour_utc": utc_key(issue),
                    "valid_time_utc": utc_key(issue + horizon * HOUR),
                    "proxy_target": str(target),
                    **dict.fromkeys(selection.MODELS_ORDER, str(target)),
                }
                if output == "temperature_2m":
                    for name in ("persistence", "climatology", "random_forest"):
                        row[name] = str(target + 1)
                    row["sarimax"] = str(target + (2 if horizon == 24 else 0))
                    if not index:
                        row["lstm"] = ""
                if output == "wind_direction_10m" and not index:
                    row["persistence"] = "1"
                if output == "precipitation":
                    row["persistence"] = str(target + 0.5)
                    row["lstm"] = str(0 if not index else target + 0.6)
                    row["random_forest"] = str(target + 0.2)
                yield row


def test_common_keys_and_incumbent_safeguards():
    outputs, physical, cohort = selection.compare(comparison_rows())
    assert len(cohort) == 64
    assert selection.compare(comparison_rows())[2] == cohort
    temperature = outputs["temperature_2m"]
    first = temperature["horizons"][1]
    assert first["eligible_targets"] == 2
    assert {row["count"] for row in first["paired"].values()} == {1}
    decision = selection.decide(
        "temperature_2m", temperature, physical["violations"]["temperature_2m"]
    )
    assert decision["recommendation"] == "persistence"
    assert decision["candidates"]["lstm"]["coverage_shortfall_horizons"] == list(HORIZONS)
    assert any("+24" in reason for reason in decision["candidates"]["sarimax"]["reasons"])
    direction = outputs["wind_direction_10m"]["horizons"][1]
    assert direction["paired"]["persistence"]["scores"]["mae"] == 1
    depth = outputs["precipitation"]
    wet_worse = selection.decide("precipitation", depth, physical["violations"]["precipitation"])
    assert "wet_rmse" in " ".join(wet_worse["candidates"]["lstm"]["reasons"])
    assert wet_worse["recommendation"] != "persistence"


def test_physical_violation_rejects_uv_challenger():
    rows = list(comparison_rows())
    for row in rows:
        if row["output"] == "uv_index":
            row["lstm"] = "0.1"
    outputs, physical, _ = selection.compare(rows)
    assert physical["deep_night_keys"] > 0
    decision = selection.decide("uv_index", outputs["uv_index"], physical["violations"]["uv_index"])
    assert "physical policy violation" in decision["candidates"]["lstm"]["reasons"]


def test_inherited_forecast_alignment():
    row = next(comparison_rows())
    pair = {
        "baselines": SimpleNamespace(rows=lambda: nullcontext(iter([row]))),
        "lstm": SimpleNamespace(rows=lambda: nullcontext(iter([{**row, "persistence": "1"}]))),
    }
    with pytest.raises(ValueError, match="forecasts or keys differ"):
        list(selection.aligned_rows(pair))


def test_parent_pins_and_missing_evidence(tmp_path, monkeypatch):
    archive = {
        "dataset_sha256": selection.ARCHIVE_SHA256,
        "legacy_manifest_sha256": selection.ACQUISITION_SHA256,
    }
    references = {}
    for family, identity in selection.PINS.items():
        parent = list(references.values())[-1].reference if references else None
        references[family] = SimpleNamespace(
            manifest={"comparison": parent, "archive": archive},
            reference={"id": identity},
            check=lambda *_: None,
        )
    monkeypatch.setattr(selection, "resolve", lambda _, family, **kwargs: references[family])
    assert selection.load_generations(tmp_path) == references
    references["lstm"].manifest["comparison"] = None
    with pytest.raises(ValueError, match="pinned parent"):
        selection.load_generations(tmp_path)

    def missing(*args, **kwargs):
        raise FileNotFoundError("missing generation")

    monkeypatch.setattr(selection, "resolve", missing)
    with pytest.raises(FileNotFoundError, match="missing generation"):
        selection.load_generations(tmp_path)


def test_serialized_comparison_integrity(tmp_path):
    report = {"outputs": {"us_aqi": {"horizons": {1: 0.5, 2: 0.5, 10: 0.5}, "score": 0.5}}}
    manifest = {
        "version": 1,
        "evaluation_protocol": VERSION,
        "cohort": {"keys_sha256": selection.COHORT_SHA256},
        "comparison_sha256": selection.document_hash(report),
    }
    identity = selection.document_hash(manifest)
    (tmp_path / "manifest.json").write_text(json.dumps({"id": identity, **manifest}))
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps({"manifest_id": identity, **report}))
    assert selection.verify_comparison(tmp_path)["id"] == identity
    report["outputs"]["us_aqi"]["score"] = 0
    path.write_text(json.dumps({"manifest_id": identity, **report}))
    with pytest.raises(ValueError, match="does not match"):
        selection.verify_comparison(tmp_path)


def test_tree_shap_component_additivity_and_schema(tmp_path):
    pytest.importorskip("shap")
    matrix = np.array([[1, 2], [3, np.nan], [4, 3], [5, 4], [7, 6]], dtype=float)
    imputer = SimpleImputer().fit(matrix)
    data = imputer.transform(matrix)
    occurrence = RandomForestClassifier(n_estimators=4, random_state=5).fit(data, [0, 0, 1, 1, 1])
    intensity = RandomForestRegressor(n_estimators=4, random_state=5).fit(data[2:], [1, 2, 3])
    names = ("temperature", "humidity")
    forest = Forest("precipitation", occurrence, imputer, names, intensity=intensity)
    first = tree_components(forest, matrix, names)
    assert first == tree_components(forest, matrix, names)
    assert len(first) == 2
    assert "hurdle" in first[0]["target"]
    assert max(row["maximum_additivity_error"] for row in first) < 1e-6
    artifact = tmp_path / "explanations.json"
    artifact.write_text(json.dumps({"version": 1, "protocol": VERSION, "forest": first}))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"version": 1, "explanations_sha256": checksum(artifact)})
    )
    assert verify_explanations(tmp_path)["forest"][0]["prediction"] == first[0]["prediction"]
    artifact.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        verify_explanations(tmp_path)
    with pytest.raises(ValueError, match="feature order"):
        tree_components(forest, matrix, names[::-1])


def test_lstm_attribution_completeness_and_feature_order():
    import torch
    from threadpoolctl import threadpool_limits

    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(), threadpool_limits(limits=2):
            torch.manual_seed(11)
            model = ForecastLSTM(4).eval()
            sequence = np.ones((2, 48, len(SEQUENCE_COLUMNS)), dtype=np.float32)
            future = np.full((2, 24, len(FUTURE_COLUMNS)), 0.5, dtype=np.float32)
            result = explain_sequence(model, sequence, future, "us_aqi", 24)
            assert result == explain_sequence(model, sequence, future, "us_aqi", 24)
            assert result["status"] == "verified"
            assert result["maximum_completeness_error"] < 0.005
            assert result["sequence_offsets_hours"] == list(range(-47, 1))
            assert np.array(result["sequence_contribution"]).shape == sequence.shape
            with pytest.raises(ValueError, match="frozen input schema"):
                explain_sequence(model, sequence[:, :-1], future, "us_aqi", 24)
    finally:
        torch.set_num_threads(previous)


def test_explanations_require_exact_comparison_and_benchmark_binding(tmp_path, monkeypatch):
    artifact = tmp_path / "manifest.json"
    artifact.write_text("{}")
    bundle = SimpleNamespace(
        path=tmp_path,
        reference={"id": "generation"},
        manifest={"files": {"model": "digest"}, "archive": {"id": "archive"}},
    )
    manifest = {
        "id": "approved",
        "final_test": "sealed",
        "archive": {"id": "archive"},
        "generations": {
            "lstm": {
                "id": "generation",
                "files": {"model": "digest"},
                "manifest_sha256": checksum(artifact),
            }
        },
    }
    monkeypatch.setattr("atmosiq.explain.verify_comparison", lambda _: manifest)
    check_comparison(tmp_path, "approved", {"lstm": bundle})
    with pytest.raises(ValueError, match="pinned, sealed"):
        check_comparison(tmp_path, "different", {"lstm": bundle})
    manifest["generations"]["lstm"]["files"]["model"] = "different"
    with pytest.raises(ValueError, match="bindings differ"):
        check_comparison(tmp_path, "approved", {"lstm": bundle})
