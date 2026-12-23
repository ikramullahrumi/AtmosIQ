# AtmosIQ

AtmosIQ is a Lahore weather and air-quality forecasting project for 10Pearls SHINE Cohort 10. The current implementation is on [develop](https://github.com/ikramullahrumi/AtmosIQ/tree/develop). The default branch, `main`, is reserved for releases.

| Area | Current capability |
| --- | --- |
| Historical data | Hourly ERA5 reanalysis, archived GFS UV forecasts, and CAMS modeled US AQI via Open-Meteo. The frozen research archive covers 17,520 hours from December 2024 through November 2026 and retains source and grid provenance. |
| Forecasting research | Climatology, same-hour-yesterday persistence, SARIMAX, and Random Forest cover horizons +1 through +24. The six categories yield eight outputs: AQI, temperature, total precipitation, rain probability, relative humidity, UV index, wind speed, and wind direction. |
| Evaluation and artifacts | Retrospective validation uses archive proxies. Historical publication times and accuracy against independent observations remain unverified. Local benchmark generations bind checksums, provenance, and comparison inputs. Final-test results remain sealed. |
| Operational collection | The local single-writer pilot captures GFS weather and CAMS AQI, checks hourly coverage, and generates point-in-time features before publishing an issue. Pilot recovery has offline regression coverage. |
| Hosted services and deployment | Raw and engineered Feature Store contracts have offline coverage. Hosted Hopsworks compatibility and durable recovery remain unverified. Production scheduling is disabled, and the public dashboard has yet to be released. |

LSTM, LangGraph agents, SHAP or LIME explanations, hosted model registration, automated retraining, and public deployment are planned. See the [implementation status](docs/project-progress.md) and [requirements](docs/requirements.md).

## Install and run the offline example

Clone or check out `develop` and run these commands from the repository root with Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev,forecast,forest]'
.\.venv\Scripts\python.exe -m atmosiq.cli ingest --fixture tests/fixtures/open_meteo_lahore_era5.json --start 2025-01-15 --end 2025-01-15 --output artifacts/examples/weather.json
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest
```

On POSIX, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. The fixture writes 24 UTC records with quality and provenance metadata. It needs neither provider access nor credentials. The `analysis` extra enables plots. The optional `store` extra is for hosted Feature Store work.

The CLI reads process environment variables. See [configuration examples](.env.example) for `ATMOSIQ_OUTPUT` and `ATMOSIQ_HTTP_TIMEOUT_SECONDS`. The fixture command supplies its own output path. Keep local data and generated files in the ignored `artifacts/` directory.

## Reproduce data, reports, and benchmarks

| Task | Instructions |
| --- | --- |
| Acquire or replay historical data | [January backfill](docs/lahore-historical-coverage.md), [full archive and checksum](docs/lahore-full-history.md) |
| Run exploratory analysis | [Seasonal samples](docs/lahore-data-audit.md), [full-period EDA](docs/lahore-full-history.md). Use `--no-plots` for JSON and Markdown without Matplotlib. |
| Build the feature and eligibility report | [Archive and pilot-capture prerequisites](docs/forecasting-data.md) |
| Fit and evaluate new benchmark models | [Baselines](docs/baseline-forecasting.md), [SARIMAX](docs/sarimax-forecasting.md), [Random Forest](docs/random-forest-forecasting.md) |
| Verify or adopt existing benchmark artifacts without fitting | [Benchmark artifact guide](docs/benchmark-artifacts.md) |

Fresh backfill requires provider access and may reflect provider revisions. Exact historical replay requires the retained checkpoints. Exact benchmark verification requires the frozen inputs and trusted artifact digests or generation IDs. The public checkout includes the offline fixture and tests. The original full archive and fitted benchmark files are stored separately.

Development has used AI coding assistance. The repository's commit and pull request history records the implementation and verification evidence.
