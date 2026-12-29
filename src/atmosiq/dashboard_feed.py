"""Export the public projection of a verified completed operational publication."""

import argparse
import json
from pathlib import Path

from atmosiq.dashboard_data import read_bounded
from atmosiq.mlops import checked_handoff, publication_result
from atmosiq.publication import LIMIT, canonical, load
from atmosiq.time import timestamp, utc_hour

HANDOFF_LIMIT = 8_000_000
MARKER_LIMIT = 32_000


def verified_snapshot(slot, handoff_bytes, marker, public, previous=None):
    if utc_hour(slot) != slot:
        raise ValueError("dashboard export requires an exact issue hour")
    handoff, _ = checked_handoff(handoff_bytes, slot)
    expected = publication_result(handoff)
    if (
        handoff["schema_version"] != 2
        or expected["status"] != "completed"
        or expected.get("publication") != "verified"
        or marker != canonical(expected)
        or public != canonical(handoff["public"])
    ):
        raise ValueError("completed handoff and independently read publication do not agree")
    if previous is not None:
        existing = load(previous)
        if existing["mode"] != "live" or existing["issue"] is None:
            raise ValueError("existing public snapshot is not a live issue")
        existing_slot = timestamp(existing["issue"]["issue_time"])
        if existing_slot > slot or (existing_slot == slot and previous != public):
            raise ValueError("public issue cannot be replaced with older or conflicting evidence")
    return public


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", required=True, type=timestamp)
    parser.add_argument("--handoff", required=True, type=Path)
    parser.add_argument("--completion", required=True, type=Path)
    parser.add_argument("--public-readback", required=True, type=Path)
    parser.add_argument("--previous-public", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        public = verified_snapshot(
            args.slot,
            read_bounded(args.handoff, HANDOFF_LIMIT),
            read_bounded(args.completion, MARKER_LIMIT),
            read_bounded(args.public_readback, LIMIT),
            read_bounded(args.previous_public, LIMIT) if args.previous_public else None,
        )
        with args.output.open("xb") as output:
            output.write(public)
    except (OSError, ValueError, KeyError, TypeError):
        parser.exit(1, "Verified dashboard export rejected.\n")
    print(json.dumps({"state": "verified", "bytes": len(public)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
