# AtmosIQ

AtmosIQ is a Lahore weather and air-quality forecasting project for 10Pearls SHINE Cohort 10. Reviewed qualification releases are available on [main](https://github.com/ikramullahrumi/AtmosIQ/tree/main). The [public Streamlit dashboard](https://atmosiq-shine.streamlit.app/) provides demonstration mode and reports current live-feed availability.

| Area | Current capability |
| --- | --- |
| Historical data | Hourly ERA5 reanalysis, archived GFS UV forecasts, and CAMS modeled US AQI via Open-Meteo. The frozen research archive covers 17,520 hours from December 2024 through November 2026 and retains source and grid provenance. |
| Forecasting research | Climatology, same-hour-yesterday persistence, SARIMAX, Random Forest and PyTorch LSTM cover hours +1 through +24 for all eight outputs. |
| Evaluation and artifacts | Retrospective validation uses archive proxies. Benchmark generations retain their checksums, provenance and comparison inputs. Operational evaluation uses verified receipt times and independent target evidence. The frozen retrospective holdout stays sealed. |
| Operational collection | GFS and CAMS data pass capture coverage and immutable readback checks. The bounded unattended capture pilot has an approved UTC window, resource limits and a 48-hour review. |
| Hosted services and deployment | Hopsworks qualification verified raw capture and engineered feature readback, repeat-upsert idempotency, research Registry retrieval and isolated recovery. The public live feed and source-compatible trained-model qualification remain open. |

The four LangGraph agents share a Forecast Ledger. The research dashboard exposes verified TreeSHAP evidence where available. See the [technical report](docs/final-technical-report.md), [implementation status](docs/project-progress.md) and [requirements](docs/requirements.md) for acceptance evidence and remaining work.

## Install and run the offline example

Check out `main` and run these commands from the repository root with Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements/forecast-windows.txt -r requirements/dashboard-windows.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m atmosiq.cli ingest --fixture tests/fixtures/open_meteo_lahore_era5.json --start 2025-01-15 --end 2025-01-15 --output artifacts/examples/weather.json
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest
```

On Linux, use `.venv/bin/python` and the corresponding `forecast-linux.txt` and `dashboard-linux.txt` locks. The fixture writes 24 UTC records with quality and provenance metadata using local data. The isolated Store runtime uses its own platform lock.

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
