"""Index operational issue markers by actual forecast hour."""

import json
from datetime import datetime
from pathlib import Path

from atmosiq.ingestion.storage import write_snapshot
from atmosiq.time import timestamp, utc_hour, utc_key

INDEX = "issue-index.json"
SLOT_FORMAT = "%Y%m%dT%HZ"


def rebuild_index(root: Path) -> dict[str, str]:
    entries = {}
    for path in sorted(root.glob("*/issue.json")):
        issue = json.loads(path.read_bytes())
        if issue.get("schema_version") == 2 and issue.get("status") == "complete":
            hour = timestamp(issue["issue_hour_utc"])
            slot = timestamp(issue["scheduled_hour_utc"])
            if hour != utc_hour(hour) or path.parent.name != slot.strftime(SLOT_FORMAT):
                raise ValueError(f"invalid issue identity at {path}")
            key = utc_key(hour)
            if key in entries:
                raise ValueError(f"multiple operational markers for {key}")
            entries[key] = path.parent.name
    write_snapshot(root / INDEX, entries)
    return entries


def issue_index(root: Path) -> dict[str, str]:
    try:
        entries = json.loads((root / INDEX).read_bytes())
    except FileNotFoundError:
        return rebuild_index(root)
    if not isinstance(entries, dict) or any(not isinstance(slot, str) for slot in entries.values()):
        raise ValueError(f"invalid operational issue index at {root / INDEX}")
    return entries


def indexed_marker(root: Path, entries: dict, hour: str) -> Path | None:
    token = entries.get(hour)
    if token is None:
        return None
    slot = datetime.strptime(token, SLOT_FORMAT)
    if slot.strftime(SLOT_FORMAT) != token:
        raise ValueError("invalid scheduled slot in operational issue index")
    path = root / token / "issue.json"
    try:
        issue = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    # An interrupted attempt can leave an index entry before the healthy marker is published.
    return path if issue.get("issue_hour_utc") == hour else None
