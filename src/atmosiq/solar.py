"""Lahore solar geometry and a conservative hourly UV constraint."""

from calendar import isleap
from datetime import UTC, datetime
from functools import lru_cache
from math import asin, cos, degrees, radians, sin, tau

from atmosiq.config import LAHORE_LATITUDE, LAHORE_LONGITUDE
from atmosiq.time import HOUR, as_utc

DEEP_NIGHT = -6.0


@lru_cache(maxsize=8192)
def solar_elevation(valid: datetime) -> float:
    """NOAA fractional-year approximation, evaluated at a UTC instant."""
    if valid.utcoffset() is None:
        raise ValueError("solar position requires a timezone")
    utc = valid.astimezone(UTC)
    hour = utc.hour + utc.minute / 60 + (utc.second + utc.microsecond / 1e6) / 3600
    phase = tau * (utc.timetuple().tm_yday - 1 + (hour - 12) / 24) / (365 + isleap(utc.year))
    equation = 229.18 * (
        0.000075
        + 0.001868 * cos(phase)
        - 0.032077 * sin(phase)
        - 0.014615 * cos(2 * phase)
        - 0.040849 * sin(2 * phase)
    )
    declination = (
        0.006918
        - 0.399912 * cos(phase)
        + 0.070257 * sin(phase)
        - 0.006758 * cos(2 * phase)
        + 0.000907 * sin(2 * phase)
        - 0.002697 * cos(3 * phase)
        + 0.00148 * sin(3 * phase)
    )
    hour_angle = radians(((hour * 60 + equation + 4 * LAHORE_LONGITUDE) % 1440) / 4 - 180)
    latitude = radians(LAHORE_LATITUDE)
    elevation = sin(latitude) * sin(declination) + cos(latitude) * cos(declination) * cos(
        hour_angle
    )
    return degrees(asin(max(-1.0, min(1.0, elevation))))


def deep_night(elevation: float, previous_elevation: float) -> bool:
    return max(elevation, previous_elevation) <= DEEP_NIGHT


def constrain_uv(value: float, valid: datetime) -> float:
    """Use the valid instant and preceding endpoint to retain twilight hours."""
    valid = as_utc(valid)
    night = deep_night(solar_elevation(valid), solar_elevation(valid - HOUR))
    return 0.0 if night else max(value, 0.0)
