"""UTC time keys and Lahore calendar time."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from atmosiq.config import LAHORE_TIMEZONE

HOUR = timedelta(hours=1)
LOCAL_TIME = ZoneInfo(LAHORE_TIMEZONE)


def as_utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return value.astimezone(UTC)


def timestamp(value: str) -> datetime:
    return as_utc(datetime.fromisoformat(value))


def utc_hour(value: datetime) -> datetime:
    return as_utc(value).replace(minute=0, second=0, microsecond=0)


def utc_key(value: datetime) -> str:
    return as_utc(value).isoformat(timespec="seconds").replace("+00:00", "Z")


def available_at_issue(
    issue: datetime, available: datetime | None, *, run: datetime | None = None, forecast=False
) -> bool:
    for value in (issue, available, run):
        if value is not None:
            as_utc(value)
    if forecast:
        return run is not None and available is not None and run <= available <= issue
    return available is not None and available <= issue
