# Lahore forecasting data foundation

This milestone connects hourly provider capture to point-in-time features and defines the historical target grid. The [approved requirements](requirements.md) and [historical quality assessment](lahore-full-history.md) describe the forecasting scope and the source dataset. Implementation is tracked in [issue #8](https://github.com/ikramullahrumi/AtmosIQ/issues/8).

## Availability and provider consistency

| Track | Allowed inputs | Evaluation use |
|---|---|---|
| Verified | Lahore calendar features, exact responses captured by the issue cutoff, or versions tied to verified provider publication | Operational evaluation once eligible outcomes and enough consecutive issues are available |
| Evidence-supported | Records tied to a documented and empirically justified availability rule, plus verified inputs | Conditional evaluation with the assumed lag and sensitivity disclosed. No historical environmental field currently qualifies. |
| Retrospective | ERA5 reanalysis, modeled CAMS AQI, and stitched archived GFS UV with unresolved publication timing | EDA and candidate target assessment. The shared feature builder emits only calendar features on this track. |

The bounded source investigation reused the archived-run probes from the historical assessment. The early GFS probe returned HTTP 400. The later GFS probe and early IFS probe identified initialization and valid hours without establishing publication time for the captured versions. Typical release delays and current model-update metadata cannot validate individual historical releases. Reopen the investigation if versioned publication evidence becomes available. Until then, use a calendar-only historical input set and accumulate verified hourly inputs prospectively. [Historical forecast archive](https://open-meteo.com/en/docs/historical-forecast-api) · [Single Runs API](https://open-meteo.com/en/docs/single-runs-api) · [Model updates](https://open-meteo.com/en/docs/model-updates)

| Forecast output | Unit | Historical source and input eligibility | Operational source and target limitation |
|---|---|---|---|
| US AQI | US AQI index | CAMS grid estimate, retrospective | CAMS global modeled AQI. PM2.5 agreement at one site cannot validate composite AQI. Extreme index values remain modeled, with the limitations in the historical assessment. |
| Air temperature | °C | ERA5 reanalysis, retrospective | GFS grid forecast. Single-site ERA5 comparison exists. |
| Total precipitation | mm | ERA5 total precipitation, retrospective | GFS total precipitation, including rain, showers and snow. Independent amount validation is pending. |
| Rain probability | Probability | ERA5 liquid rain, retrospective | A binary candidate label marks liquid rain of at least 0.1 mm in the preceding hour. The captured GFS probability is retained as a distinct provider field and excluded from the shared inputs and labels. |
| Relative humidity | % | ERA5 reanalysis, retrospective | GFS grid forecast. Single-site ERA5 comparison shows substantial bias. |
| UV index | Index | Archived GFS forecast, publication unresolved | GFS forecast on the live feed. The shared model family leaves unresolved run and version differences. Independent UV validation is pending. |
| Wind speed | km/h | ERA5 reanalysis, retrospective | GFS 10 m forecast. Independent wind validation is pending. |
| Wind direction | Degrees | ERA5 reanalysis, retrospective | GFS 10 m forecast. Circular comparisons and independent wind validation are pending. |

All eight historical outputs are **candidate proxies**. ERA5 and live GFS have distinct grids, time semantics and forecast errors. CAMS supplies modeled US AQI for both tracks. Acquisition proves availability of the captured version and preserves those differences. [Open-Meteo Forecast API](https://open-meteo.com/en/docs) · [Air Quality API](https://open-meteo.com/en/docs/air-quality-api)

The ARC Lahore comparison matched 161 hourly pairs for each available variable across October 5–11, 2026. ERA5 temperature had a mean bias of −3.97 °C and a mean absolute error (MAE) of 3.97 °C. Relative humidity bias and MAE were both 27.38 percentage points. CAMS PM2.5 bias was −10.24 µg/m³ and MAE was 17.59 µg/m³. This one-site source comparison falls within the planned test dates and is diagnostic only. Keep it out of calibration, proxy selection and model selection. Use independent earlier or prospective comparisons for those decisions and reserve a held-out period for final model scoring. No proxy is promoted by this report.

## Collection and features

`collect` stores each response with native source provenance, units, grid and record type. The issue records the requested hourly slot, actual UTC issue hour and exact issue cutoff. Each response has valid times, successful acquisition time, availability evidence and provider run time if explicitly returned. `available_at` equals acquisition time for these captures. A missing stitched-run timestamp remains null. A late run uses its actual hour and reports missed hours. Atomic checkpoints let retries resume a partial hour and replay a completed issue. The caller serializes collection runs.

The shared `feature_row` entry point uses a fixed cutoff for the entire row. Only valid times at or before the issue hour enter environmental features. Live inputs must also belong to a capture completed by that cutoff. Eligible revisions are selected by verified evidence and availability, with source and quality metadata retained. Calendar hour, day, weekday and month use Lahore UTC+05:00. Daily and annual sine and cosine include the leap-year calendar. Environmental outputs include exact 1/3/24-hour lags, one-hour changes, and 6/24-hour trailing means ending at the issue hour. Means require a full window. Coverage, imputation and assumed-input counts accompany each window.

Temperature, humidity and wind speed may carry forward from an eligible value at most two hours old. Total precipitation, liquid rain, AQI, UV and wind direction keep missing values null. Missingness, imputation, age and availability accompany current values. Zero rain, UV and wind speed are valid. All values must be finite, temperatures must be at least −273.15 °C, humidity must be 0–100%, directions must be 0–360°, and precipitation, UV, AQI and wind speed must be nonnegative. Direction uses a circular mean, shortest angular change, and sine and cosine. A same-source wind speed below 1 km/h, or an absent speed, leaves direction undefined. Future records cannot alter an earlier issue. Any future learned preprocessing must fit only the eligible training partition.

The Actions workflow is prepared for a pilot and remains unreleased. Its guarded hourly schedule uses UTC minute 8, restores recent checkpoint artifacts and retains each issue or partial attempt for 35 days. It derives the intended slot from the workflow run creation time and checks gaps against recovered issues. On a cold start, a missed trigger before the first retained slot is unobservable. An Actions artifact is temporary pilot storage. A default-branch release and scheduler activation require separate approval. [GitHub Actions schedule behavior](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

### Live pilot

| Lahore slot | Actual issue time in Lahore | Sources | Missed hours |
|---|---|---|---:|
| Dec 9, 2026, 15:00 | 15:29:17 | GFS and CAMS | 0 |
| Dec 10, 2026, 00:00 | 00:34:22 | GFS and CAMS | 8 |
| Dec 10, 2026, 01:00 | 01:00:10 | GFS and CAMS | 0 |

The December 10 slots verified two consecutive hourly cycles. Both responses for each issue were acquired before its cutoff, with all eight current environmental inputs present. Both feeds left the explicit forecast reference timestamp unresolved. Replaying the completed slots used saved checkpoints and preserved the original manifest times. Rebuilding the feature report after 01:00 reproduced both earlier feature rows exactly. The gap before the 00:00 issue appears in its manifest as 11:00–18:00 UTC on December 9.

## Targets and split counts

The target key is location, issue hour, output and integer horizon. Every issue has 192 keys across eight outputs and +1 through +24. The row retains target valid time, candidate value, source, type, known-by timestamp and eligibility status. A usable value requires a measured or validated proxy label with evidence at or after its valid hour and at or before the evaluation or fitting cutoff. The checksum-matched historical dataset was known by 09:54:39 UTC on December 9, 2026, when its acquisition finished. Provider publication for the individual values remains unresolved. Labels stay masked across split boundaries, when invalid or missing, or when eligibility is unresolved. Rain occurrence is binary. Wind direction targets are normalized to [0°, 360°) and stay missing under calm conditions or when historical wind speed is unavailable.

| Partition | UTC dates, inclusive | Raw issue hours | Candidate keys at +1 / +24 for each output except direction | Wind direction candidates at +1 / +24 | Usable keys per output and horizon |
|---|---|---:|---:|---:|---:|
| Training | Dec 1, 2024–May 31, 2026 | 13,128 | 13,127 / 13,104 | 13,034 / 13,011 | 0 |
| Validation | Jun 1–Aug 31, 2026 | 2,208 | 2,207 / 2,184 | 2,186 / 2,163 | 0 |
| Final test | Sep 1–Nov 30, 2026 | 2,184 | 2,183 / 2,160 | 2,161 / 2,138 | 0 |

The approved dates produce 17,520 issue hours. For horizon `h`, the starting candidate count is the partition size minus `h`. For wind direction, calm winds remove 93 more candidates in training, 21 in validation and 22 in the final test at each horizon. `splits.json` lists the counts independently for every output and horizon. The final test partition remains isolated from future model selection, hyperparameter tuning and preprocessing calibration.

## Feature Store and reproduction

`lahore_operational_raw` v1 uses location, source, field, valid time and acquisition time as its key. `lahore_hourly_features` v1 uses location, issue hour, actual issue cutoff and track. UTC timestamps and evidence enable as-of filtering when a hosted reader is added. Millisecond conversion rounds recorded evidence up so it cannot arrive early. Local schema checks and an offline SDK double verify duplicate-free upserts and bounded readback. Hosted compatibility and free-tier access remain unverified because the Hopsworks project and API key are unavailable in this environment. The optional `store` extra supports a bounded write and readback on an existing project. Routine CI remains credential-free.

Use the preserved historical snapshot, acquisition manifest, and OpenAQ exports from the historical milestone. Aligned data, raw responses and reports stay under ignored `artifacts/` paths.

```powershell
.\.venv\Scripts\python.exe -m atmosiq.cli collect
.\.venv\Scripts\python.exe -m atmosiq.foundation `
    --history artifacts/lahore-full/dataset.json `
    --manifest artifacts/lahore-full/audit/manifest.json `
    --captures artifacts/lahore-live `
    --stations artifacts/lahore-station `
    --output-dir artifacts/forecasting-data
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest --basetemp artifacts/pytest-forecasting-gate-b
git diff --check
```

For a later approved hosted test, install `.[store]`, use securely supplied `HOPSWORKS_PROJECT` and `HOPSWORKS_API_KEY` values, and add `--hosted-smoke` to the foundation command. The smoke test writes the same bounded sample twice and checks that it reads back each key once. [Hopsworks Feature Group API](https://docs.hopsworks.ai/latest/python-api/hsfs/feature_group/)

The work advances R01–R08, R10, R24, R33, R35–R38, R44 and R45. Hosted storage, scheduled runs, label qualification and forecasting readiness still require evidence.

The [baseline forecasting report](baseline-forecasting.md) records a separately scoped research policy for the frozen proxy archive. The strict eligibility counts above still apply to the availability-qualified path.
