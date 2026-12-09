# AtmosIQ
AtmosIQ — An agentic weather and air quality intelligence system featuring 24-hour multi-metric forecasting, explainable ML, LangGraph agents, automated MLOps, drift detection, intelligent alerts, and an interactive dashboard. Built for 10Pearls SHINE Cohort 10.

The first application command ingests hourly Lahore weather from Open-Meteo's ERA5 archive or a local fixture and writes a validated JSON snapshot. The archive supplies gridded reanalysis for temperature, humidity, precipitation amount, wind speed, and wind direction. [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)

## Install and test

Use Python 3.13. On Windows PowerShell:

```powershell
python -m venv .venv
\.venv\Scripts\python.exe -m pip install -e '.[dev]'
\.venv\Scripts\python.exe -m ruff check .
\.venv\Scripts\python.exe -m pytest
```

In a POSIX shell, use `.venv/bin/python` in place of `\.venv\Scripts\python.exe`. The tests use local fixtures and simulated HTTP responses.

## Run the ingestion command

```powershell
\.venv\Scripts\python.exe -m atmosiq.cli ingest --fixture tests/fixtures/open_meteo_lahore_era5.json --start 2025-01-15 --end 2025-01-15
```

The synthetic fixture produces 24 hourly records in `artifacts/lahore-weather.json`. For a live archive request, use `--live` in place of `--fixture` and its path. Both dates are inclusive UTC dates. The archive publishes ERA5 with a lag, so use historical dates. The API's free endpoint is for non-commercial use. [Open-Meteo archive coverage](https://open-meteo.com/en/docs/historical-weather-api) · [API terms](https://open-meteo.com/en/terms)

The snapshot includes records, units, source and grid provenance, and a quality summary. Identical duplicate timestamps collapse to one row. Missing hours are listed separately from records with null fields. An invalid response or conflicting duplicate fails without replacing an earlier snapshot. A successful replay replaces the destination with a single snapshot for the requested window.

Use `--output` to write a different snapshot or set `ATMOSIQ_OUTPUT` as the default path. Set `ATMOSIQ_HTTP_TIMEOUT_SECONDS` to change the live request timeout. The settings in `.env.example` can be exported in your shell. The command reads the process environment.

See the [requirements](docs/requirements.md) and [project progress tracker](docs/project-progress.md) for implementation status, provider coverage, and the next milestone.
