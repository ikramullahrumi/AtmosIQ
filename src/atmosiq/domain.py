"""AtmosIQ field names, units and physical bounds."""

CITY = "lahore"
CALM_WIND_LIMIT = 1.0
RAIN_OCCURRENCE = "rain_event"
RAIN_EVENT_MM = 0.1

FIELDS = {
    "temperature_2m": ("°C", -273.15, None),
    "relative_humidity_2m": ("%", 0, 100),
    "precipitation": ("mm", 0, None),
    "rain": ("mm", 0, None),
    "wind_speed_10m": ("km/h", 0, None),
    "wind_direction_10m": ("°", 0, 360),
    "uv_index": ("dimensionless", 0, None),
    "us_aqi": ("USAQI", 0, None),
    RAIN_OCCURRENCE: ("binary", 0, 1),
}
