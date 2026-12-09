# AtmosIQ project progress

**Updated December 9, 2026.** The Lahore ingestion command is merged into `develop`. The historical backfill adds a verified 30-day sample covering weather, UV, and US AQI. The [approved requirements](requirements.md) define the implementation scope and acceptance criteria.

## Verified checkpoint

- **Repository preparation complete.** GitHub CLI and SSH access were verified, the requirements and their multi-horizon correction were approved, and [PR #1](https://github.com/ikramullahrumi/AtmosIQ/pull/1) was merged into `develop`. The merge commit is `0ba028007c5c36c1bf34f2919676cc3c1a65a3e3`, with approved head `0877730fac0ed945fbada522433366b2aa4980a1` as a parent. Local `develop` matches the remote merge commit.
- **Source review partial.** The repository overview and approved requirements are available. The original roadmap, assignment briefs, and mentor materials were unavailable in the project sources reviewed. Verify the six-category scope and submission details against the briefs when available, along with the hourly horizons and dashboard coverage, the meaning of +24-hour labels, any prescribed forecasting or evaluation method, and guidance on free providers and historical coverage.
- **First application slice merged.** [PR #2](https://github.com/ikramullahrumi/AtmosIQ/pull/2) merged into `develop` at `8a5f0f50fbb306fbb0ee780175a749222f109757`. The merge includes approved head `72ddaa8a9b352e24e10bf9eabbf70b37b93daeeb`, which passed [Python CI](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/48259125723). Local and remote `develop` matched the merge commit before the historical work began.
- **Historical backfill verified.** `feat/lahore-historical-backfill` produced 720 complete, unique UTC rows across January 1–30, 2025. All 15 source checkpoints replayed offline with identical output. Ruff and all 30 offline tests passed locally. See the [coverage report](lahore-historical-coverage.md) and [feature branch workflow runs](https://github.com/ikramullahrumi/AtmosIQ/actions?query=branch%3Afeat%2Flahore-historical-backfill).
- **PR automation.** Python 3.13 CI runs lint and fixture-backed tests for pull requests targeting `develop` or `main` and pushes to either branch. `main` remains the default branch. Production schedules and deployment are pending.

## Roadmap

| Phase | Status | Dependencies | Milestone and evidence |
|---|---|---|---|
| Repository preparation | Complete | GitHub and SSH access | Approved requirements on `develop`, verified merge, and synchronized local checkout. |
| Source review and provider feasibility | Partial | Approved requirements, then provider samples and original materials where available | Map all outputs to candidate historical and hourly sources. Verify Lahore coverage, usage terms, UV coverage, AQI scale, units, observation availability, and station or grid provenance. Record gaps against the historical coverage target and reconcile source guidance when available. R01, R43, R44. |
| First runnable ingestion slice | Complete | Merged `develop` and a sample Lahore feed | The Python CLI writes UTC hourly records with grid provenance and quality results. Fixture and live archive runs passed, and PR #2 merged. R02, R33–R36, R44. |
| Historical multi-source backfill | Implemented and verified on the feature branch | First ingestion slice and three overlapping historical feeds | Backfill produced 720 aligned hours, a coverage report, and an identical offline replay. R01, R02, R33, R35, R36, R43, R44. |
| Data pipeline and EDA | Pending | Historical backfill, expanded coverage and station assessment, and viable sources for all outputs | Assess field eligibility, plan missing-input handling, and add lag and rolling features. Integrate Hopsworks raw and feature storage and per-horizon targets. Verify EDA across all six categories and consistency between backfill and hourly features. R01–R08, R27, R43–R45. |
| Forecasting and model registry | Pending | Feature and target history, EDA, and chronological split | Build the persistence baseline, compare the three model families over 18 category–family combinations, and evaluate each output at +1 through +24 and in aggregate. Deliver leakage checks, model and baseline comparison tables, a held-out evaluation, and versioned registry and promotion evidence. R09–R14, R37, R39. |
| Agents and monitoring | Pending | A registered model, forecast and observation history, and documented alert thresholds | Run Forecast, Alert, Weather Report, and Drift in one LangGraph graph. Persist the Forecast Ledger and activity logs, exercise alert and daily report triggers, verify LLM fallback behavior, and prove that tested drift breaches notify the team and initiate retraining. R15–R23, R29, R40. |
| Scheduled operations and CI/CD | Pending, with PR CI starting in the first coding milestone | Runnable pipeline and training commands, managed-service access, and a release to the default branch for production schedules | Verify hourly ingestion and inference, daily training, drift-triggered training, and daily and alert-triggered reporting. Connect workflow runs to data, models, and forecasts. Verify deployment and failure recovery. R14, R19, R20, R24, R32, R38, R40. |
| Dashboard, release, and submission | Pending | Stored forecast issues and logs, explanations, and hosted automation | Publish a signed-out dashboard with all six categories and 24 horizons per issue, reports, activity and monitoring views, EDA, and SHAP or LIME explanations. Demonstrate a hosted source-to-dashboard run, publish the technical report and reproduction instructions, and submit the repository URL. R25, R26, R28, R30–R32. |

The requirements record January 11, 2027 at 11:59 p.m. as the submission deadline. Confirm the timezone from the original submission instructions.

## GitHub Actions and deployment checklist

- [x] Add PR CI for `develop` and `main`. Pin the direct development dependencies and run lint and fixture-backed tests without service credentials.
- [ ] Add manually runnable hourly ingestion and forecast orchestration. Verify retry and overlap behavior, publish run evidence, then enable the hourly schedule with a reporting path for daily and new-alert events.
- [ ] Add scheduled and manual training plus a drift-triggered dispatch. Verify least-privilege permissions, deduplicate overlapping training requests, and link workflow runs to registry decisions.
- [ ] Configure only the service credentials needed for hosted jobs through repository or environment secrets. Verify failure handling for upstream APIs, Hopsworks, model loading, and LLM calls.
- [ ] Choose the deployment path after confirming hosting and service access. Run a signed-out dashboard smoke test, verify the ingestion-to-forecast links, and document how to recover a failed release.

Production schedules depend on the workflow files being present on `main`, the current default branch. Release the workflows there through the normal reviewed merge path. [GitHub Actions workflow triggers](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

## Requirement progress

- **Complete:** R34 configures the study area on `develop`. R02 is verified on the historical feature branch with one record per Lahore hour, exact UTC alignment, declared field sources in overlapping periods, and duplicate-free replay.
- **Partial:** R01 and R43 have 30 days of weather, UV, and modeled AQI evidence. Seasonal coverage, direct station comparison, and operational feeds remain open. R33 stores UTC, with dashboard timezone conversion pending. R35 has resumable historical checkpoints, with operational incremental ingestion pending. R36 has per-source and per-field quality counts, with imputation accounting pending. R44 preserves classification, grid, model, units, and valid times. Verified per-record availability and forecast issue times remain open. R38 has credential-free local execution and CI, with hosted secrets pending.
- **Pending:** Other application requirements remain open, including R24 production schedules, R27 EDA, feature storage, modeling, and the dashboard. The rain-event label in this sample precedes the model training work in R08 and R39.

## Lahore provider feasibility

See the [30-day coverage report](lahore-historical-coverage.md) for the selected historical feeds, units, timing limitations, alignment, and reproducibility evidence. The initial endpoint discovery results are recorded below.

| Candidate | Verified evidence | Outstanding work |
|---|---|---|
| Open-Meteo Historical Weather API | The CLI retrieved all 24 ERA5 hours on January 15, 2025 from grid 31.5° N, 74.25° E. Temperature was in °C, humidity in %, precipitation in mm, wind speed in km/h, and bearing in degrees. The documented ERA5 dataset is global and updates daily with a five-day lag. [Archive documentation](https://open-meteo.com/en/docs/historical-weather-api) | Audit the full backfill interval. ERA5 is a reanalysis estimate and its delay limits use as a near-real-time feed. |
| Open-Meteo Forecast API and Historical Forecast API | Three hourly forecast samples on December 9, 2026 included weather, precipitation probability in %, and dimensionless UV. The historical forecast endpoint returned 24 UV values on January 15, 2025. Both samples came from grid 31.529° N, 74.390° E. [Forecast documentation](https://open-meteo.com/en/docs) · [Historical Forecast documentation](https://open-meteo.com/en/docs/historical-forecast-api) | Check full UV history, source model continuity, and timing metadata. Treat the archived values as model outputs and determine which can serve as training targets or issue-time inputs. |
| Open-Meteo Air Quality API | Three hourly Lahore samples from the global CAMS grid near 31.50° N, 74.40° E included US AQI, PM2.5 and PM10 in µg/m³, and UV. The global CAMS feed has a documented 12-hour update cadence and three-hour native resolution. [Air Quality documentation](https://open-meteo.com/en/docs/air-quality-api) | Audit historical Lahore availability, hourly output behavior, and AQI scale consistency. Treat this feed as model-derived. |
| OpenAQ and AQICN | OpenAQ documents keyed station and sensor access with a free limit of 60 requests per minute and 2,000 per hour. AQICN documents token-based station AQI and restricts redistribution of cached or archived data. [OpenAQ locations](https://docs.openaq.org/resources/locations) · [OpenAQ limits](https://docs.openaq.org/using-the-api/rate-limits) · [AQICN API and terms](https://aqicn.org/api/) | Confirm Lahore station IDs, current coverage, historical depth, reporting latency, source licenses, and terms for repository or dashboard use before ingesting or republishing station data. |
| OpenWeather | The free plan lists a five-day forecast at three-hour resolution. [OpenWeather pricing](https://openweathermap.org/price) | Assess useful fields against the hourly target and free-use terms during provider selection. The initial pipeline makes no OpenWeather calls. |

Open-Meteo's free endpoint is for non-commercial use. Its published limits are 600 requests per minute, 5,000 per hour, 10,000 per day, and 300,000 per month. Larger requests can count as multiple calls. Attribute Open-Meteo and the underlying providers, including Copernicus for ERA5 and CAMS data. [Terms](https://open-meteo.com/en/terms) · [Request accounting](https://open-meteo.com/en/pricing) · [Licensing and attribution](https://open-meteo.com/en/license)

## Next coding milestone

Run exploratory analysis on the integrated sample and expand the coverage audit across seasons. Measure source gaps, lag and update behavior, rain-event balance, circular wind characteristics, and agreement between modeled and measured AQI where available. Use the findings to define eligible features and targets, then build the first Hopsworks feature groups and verify issue-time leakage controls before model training.

Update this tracker in the same change as each milestone with its status, evidence links or commands, blockers, and next action. Close a requirement in the requirements document when its acceptance criteria have evidence. Routine code, tests, and documentation can proceed within the approved scope. Bring material scope or architecture decisions, repository settings changes, public deployment decisions, and merges back for explicit approval.
