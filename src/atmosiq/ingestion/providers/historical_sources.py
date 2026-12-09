"""Source contracts for the Lahore historical backfill."""

from dataclasses import replace

from atmosiq.ingestion.providers.open_meteo import ARCHIVE, HourlySource

WEATHER = replace(
    ARCHIVE,
    name="era5_weather",
    fields={**ARCHIVE.fields, "rain": ("mm", 0, None)},
    time_basis="UTC. Total precipitation and liquid rain each cover the preceding hour.",
)

UV = HourlySource(
    name="gfs_uv",
    endpoint="https://historical-forecast-api.open-meteo.com/v1/forecast",
    model="gfs_seamless",
    record_type="archived_forecast",
    fields={"uv_index": ("", 0, None)},
    parameters={"models": "gfs_seamless"},
    attribution="Open-Meteo and NOAA National Centers for Environmental Prediction (GFS)",
    time_basis="UTC forecast valid time.",
    timing_limit="The stitched archive lacks per-row forecast issue and publication times.",
)

AQI = HourlySource(
    name="cams_aqi",
    endpoint="https://air-quality-api.open-meteo.com/v1/air-quality",
    model="cams_global",
    record_type="modeled_aqi",
    fields={"us_aqi": ("USAQI", 0, None)},
    parameters={"domains": "cams_global"},
    attribution="Open-Meteo and Copernicus Atmosphere Monitoring Service (CAMS)",
    time_basis="UTC model valid time on the United States AQI scale.",
    timing_limit="Global CAMS updates every 12 hours at three-hour native resolution. "
    "This endpoint returns hourly data without per-row issue or availability times.",
)

HISTORICAL_SOURCES = (WEATHER, UV, AQI)
