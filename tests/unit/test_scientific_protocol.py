from datetime import timedelta, timezone

import numpy as np
import pytest

from atmosiq.baselines import issue_hours
from atmosiq.evaluation import (
    DIRECTION,
    RAIN,
    ForecastKey,
    evaluate_group,
    scientific_summary,
    selection_loss,
)
from atmosiq.protocol import (
    MAX_HORIZON,
    PROTOCOL,
    VERSION,
    ExperimentBudget,
    IncompleteExperiment,
    select_candidate,
)
from atmosiq.random_forest import partition_keys
from atmosiq.solar import constrain_uv
from atmosiq.targets import HORIZONS, SPLITS
from atmosiq.time import HOUR, timestamp


def test_partitions_preserve_final_test_and_share_forecast_keys():
    assert PROTOCOL.test == SPLITS[2]
    assert PROTOCOL.config()["evaluation_protocol"] == VERSION
    assert PROTOCOL.calibration.start == timestamp("2026-05-04T00:00:00Z")
    assert PROTOCOL.comparison.start == timestamp("2026-06-15T00:00:00Z")
    for span in PROTOCOL.partitions[:-1]:
        keys = partition_keys(0, (span.end - span.start) // HOUR)
        for horizon in HORIZONS:
            hours = list(issue_hours(span, horizon))
            assert hours == [
                span.start + int(index) * HOUR for index in keys.origin[keys.horizon == horizon]
            ]
            assert hours[-1] + horizon * HOUR == span.end - HOUR
        assert list(issue_hours(span, MAX_HORIZON))[-1] == span.end - 25 * HOUR


def test_candidate_plan_requires_all_attempts_and_breaks_ties_by_declared_order():
    order = ("compact", "expanded")
    assert select_candidate(order, {"expanded": 1, "compact": 1}) == "compact"
    assert select_candidate(order, {"expanded": 1, "compact": None}) == "expanded"
    with pytest.raises(IncompleteExperiment, match="incomplete"):
        select_candidate(order, {"compact": 0})
    with pytest.raises(IncompleteExperiment, match="memory"):
        ExperimentBudget(10, clock=lambda: 0, memory=lambda: 20, memory_limit=20).check()


def test_uv_applies_at_valid_time_with_twilight_and_timezone_consistency():
    # On this date the 01 UTC interval straddles sunrise and the 15 UTC interval
    # straddles sunset in Lahore. Both are allowed to retain a daytime contribution.
    day = timestamp("2026-06-21T00:00:00Z")
    assert constrain_uv(3, day - HOUR) == 0
    assert constrain_uv(3, day + HOUR) == 3
    assert constrain_uv(3, day + 15 * HOUR) == 3
    assert constrain_uv(3, day + 16 * HOUR) == 0
    assert constrain_uv(-1, day + 7 * HOUR) == 0
    valid = ForecastKey(day - 9 * HOUR, "uv_index", 24).valid_time
    assert constrain_uv(3, valid.astimezone(timezone(timedelta(hours=5)))) == 3


def test_paired_rain_metrics_keep_prevalence_and_missing_predictions():
    origin = PROTOCOL.comparison.start
    keys = [ForecastKey(origin + i * HOUR, RAIN, 24) for i in range(3)]
    targets = dict(zip(keys, (1, 0, 1), strict=True))
    predictions = {
        "candidate": dict(zip(keys, (1, 0.2, None), strict=True)),
        "baseline": dict(zip(keys, (0, 0.2, 0.1), strict=True)),
    }
    result = evaluate_group(RAIN, 24, targets, predictions, scientific=True)
    assert result["event_prevalence"] == {"eligible": 2 / 3, "paired": 0.5}
    assert result["paired"]["candidate"]["scores"]["brier"] == pytest.approx(0.02)
    assert result["paired_reliability"]["candidate"][-1]["event_rate"] == 1
    assert result["models"]["candidate"]["missing_predictions"] == 1
    horizons = {
        h: evaluate_group(RAIN, h, {}, {"candidate": {}, "baseline": {}}, scientific=True)
        if h < 24
        else result
        for h in HORIZONS
    }
    summary = scientific_summary(horizons)
    assert summary["plus_24_hours"] == result
    assert summary["paired"]["candidate"]["scores"]["brier"]["defined_horizons"] == 1


def test_precipitation_selection_balances_wet_and_dry_and_direction_wraps():
    dry_heavy = np.array([0, 0, 0, 4])
    assert selection_loss("precipitation", dry_heavy, np.zeros(4)) == 8
    assert selection_loss(DIRECTION, [359, 1], [1, 359]) == 4
