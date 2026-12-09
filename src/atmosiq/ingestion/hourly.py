"""UTC ingestion windows and hourly keys."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta


@dataclass(frozen=True)
class UtcWindow:
    start_date: date
    end_date: date

    def __post_init__(self) -> None:
        if self.end_date < self.start_date:
            raise ValueError("end date must be on or after start date")

    def hours(self) -> Iterator[datetime]:
        start = datetime.combine(self.start_date, time.min, tzinfo=UTC)
        day_count = (self.end_date - self.start_date).days + 1
        for hour in range(day_count * 24):
            yield start + timedelta(hours=hour)


def utc_key(timestamp: datetime) -> str:
    return timestamp.isoformat(timespec="seconds").replace("+00:00", "Z")
