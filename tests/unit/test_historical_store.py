from datetime import UTC, datetime

import pytest

from atmosiq.feature_store import checked_rows
from atmosiq.historical_store import SHADOW_COHORT, restore_shadow, shadow_rows
from atmosiq.publication import canonical, digest
from atmosiq.time import HOUR


@pytest.mark.parametrize("altered", [None, "target", "payload", "duplicate", "missing"])
def test_feature_store_shadow_readback_preserves_pinned_training_inputs(altered):
    data = {
        "purpose": "shadow_only",
        "gfs_version": "0.2.7",
        "grid": [31.5, 74.5],
        "assumed_run_age_hours": 14,
        "assumed_station_lag_hours": 1,
        "historical_provider_publication_verified": False,
        "rows": [],
    }
    for day, partition in enumerate(("fit", "validation", "comparison"), 1):
        issue = datetime(2024, 1, day, 14, tzinfo=UTC)
        data["rows"].append(
            {
                "issue": issue.isoformat(),
                "valid": (issue + HOUR).isoformat(),
                "partition": partition,
                "output": "temperature_2m",
                "horizon": 1,
                "provider": 10,
                "target": 11.3,
                "persistence": None,
                "target_type": "measured",
            }
        )
    checksum = digest(data)
    encoded = canonical(data)
    rows = checked_rows(SHADOW_COHORT, shadow_rows(encoded, checksum))
    if altered == "duplicate":
        rows[1] = rows[0].copy()
    elif altered == "missing":
        rows.pop()
    elif altered == "target":
        rows[1]["target"] = 12.8
    elif altered == "payload":
        rows[1]["payload"] = rows[1]["payload"].replace("11.3", "12.8")
    rows.reverse()
    if altered:
        with pytest.raises(ValueError):
            restore_shadow(rows, checksum, 3)
    else:
        assert restore_shadow(rows, checksum, 3) == encoded
