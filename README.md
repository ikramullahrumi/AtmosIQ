# AtmosIQ
AtmosIQ — An agentic weather and air quality intelligence system featuring 24-hour multi-metric forecasting, explainable ML, LangGraph agents, automated MLOps, drift detection, intelligent alerts, and an interactive dashboard. Built for 10Pearls SHINE Cohort 10.

AtmosIQ ingests hourly Lahore weather and builds historical datasets that align ERA5 weather, archived GFS UV, and modeled CAMS US AQI. Both commands write validated JSON snapshots. [Lahore historical coverage report](docs/lahore-historical-coverage.md)

## Install and test

Use Python 3.13. On Windows PowerShell:

```powershell
python -m venv .venv
\.venv\Scripts\python.exe -m pip install -e '.[dev,forecast,forest]'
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

## Backfill weather, UV, and AQI

```powershell
\.venv\Scripts\python.exe -m atmosiq.cli backfill --start 2025-01-01 --end 2025-01-30
```

The command writes `artifacts/lahore-history.json` with one row per expected UTC hour and an embedded `coverage` report. It checkpoints each validated source response in `artifacts/backfill-cache` in windows of up to seven days. After an interruption, rerun the same dates and checkpoint directory to download the remaining responses. Use `--checkpoint-dir` to choose a different cache, including for a fresh provider download.

```powershell
\.venv\Scripts\python.exe -m atmosiq.cli backfill --start 2025-01-01 --end 2025-01-30 --cache-only --output artifacts/lahore-history-replay.json
```

`--cache-only` replays the same checkpoints without network access. The backfill retries transient connection failures and eligible HTTP errors up to twice, subject to the provider's retry delay. A failed run preserves the last successful output. The coverage report counts missing timestamps separately from fields returned as `null`. Zero weather, UV, and rain-event values are retained. Rain events use a provisional threshold of at least 0.1 mm of liquid rain in the preceding hour.

Treat the sample as historical data for exploratory analysis. Check provider availability times before using any field as an issue-time forecast input. [Lahore historical coverage report](docs/lahore-historical-coverage.md)

The [January 2025 coverage check](docs/lahore-historical-coverage.md) documents the first 30-day backfill. The [seasonal sample audit](docs/lahore-data-audit.md) covers selected windows, station comparisons, and eligibility decisions. Run `python -m atmosiq.audit` with saved snapshots and the `analysis` extra for figures, or pass `--no-plots` for JSON and Markdown only.

For the complete December 2024–November 2026 period, the [full historical assessment](docs/lahore-full-history.md) documents request logging, cache-only replay, the dataset manifest, and the calendar-based audit command.

The [forecasting data foundation](docs/forecasting-data.md) documents the hourly pilot, issue-time features, candidate targets, and reproducible eligibility reports from `python -m atmosiq.feature_report`.

The [baseline forecasting report](docs/baseline-forecasting.md) documents the historical proxy policy and reproduces validation for climatology and same-hour-yesterday persistence.

The [SARIMAX report](docs/sarimax-forecasting.md) documents the statistical models and reproduces their rolling-origin validation against both baselines.

The [Random Forest report](docs/random-forest-forecasting.md) documents the pooled machine learning models, the architecture pilot and their paired validation against the saved benchmarks.

See the [requirements](docs/requirements.md) and [project progress tracker](docs/project-progress.md) for implementation status, provider coverage, and the next milestone.
