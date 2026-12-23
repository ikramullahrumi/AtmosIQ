# Lahore historical data audit

The bounded audit supports a separate acquisition of the candidate two-year historical period for quality assessment and broader exploratory analysis. Weather, UV, and modeled US AQI were complete in the four tested windows and on both endpoint dates. The audit leaves continuous coverage, station-based AQI validation, and issue-time feature eligibility open. [Tracking issue](https://github.com/ikramullahrumi/AtmosIQ/issues/4)

## Coverage and exploratory findings

All nine fields were populated for 1,224 unique UTC hours. The integrated checks found zero missing source hours, duplicates, null values, unit mismatches, physically invalid values, or liquid-rain totals exceeding total precipitation by more than the 0.1 mm tolerance.

| Sample | UTC dates | Complete hours | Median temperature | Peak temperature | Median modeled US AQI | Peak UV | Rain events at ≥0.1 mm |
|---|---|---:|---:|---:|---:|---:|---:|
| Winter | Jan 1–30, 2025 | 720/720 | 11.50 °C | 23.2 °C | 193 | 4.60 | 28/720 |
| Pre-monsoon | May 18–24, 2025 | 168/168 | 34.65 °C | 44.3 °C | 170 | 8.45 | 5/168 |
| Monsoon | Jul 12–18, 2026 | 168/168 | 32.20 °C | 39.5 °C | 171 | 8.40 | 13/168 |
| Post-monsoon | Oct 5–11, 2026 | 168/168 | 26.65 °C | 35.3 °C | 152 | 6.40 | 16/168 |

- The winter sample had the highest median modeled AQI. The pre-monsoon sample had the highest modeled AQI extreme, 542, and the highest ERA5 temperature. Retain the modeled extreme as a flagged value for comparison with station and provider evidence. The sampled windows have unequal durations and come from two years, so use them as comparisons of windows. [Open-Meteo US AQI definition](https://open-meteo.com/en/docs/air-quality-api)
- The ERA5 rain-event rate was 62/1,224 hours, about 5.1%, at both `>0` and `≥0.1 mm`. It fell to 39 hours at `≥0.2 mm` and 10 at `≥1 mm`. Keep 0.1 mm provisional and validate it against gauge resolution and purpose before training. Forecast rain probability should be evaluated against rain occurrence. The longest winter dry sequence was 356 hours and remained valid zero rain rather than missing values.
- Temperature and relative humidity had Pearson correlations from −0.97 to −0.88 across windows. Temperature lag-1 correlation ranged from 0.94 to 0.95. Use these as summaries of the sampled series. The 168-hour autocorrelation has pairs only in the longer winter window. The JSON report carries paired counts and excludes gaps from exact-lag comparisons.
- Wind is summarized with a circular mean, resultant length, and eight compass sectors. Nine hours of wind speed below the provisional 1 km/h calm threshold were omitted from the bearing summaries. The numerical report also includes percentile distributions, Tukey outlier counts where the interquartile range is positive, daily and UTC-hour profiles, and runs of unchanged values of at least 24 hours. Zero-dominated fields retain their zero counts when the interquartile range is zero.

## Station comparison

The comparison uses the ARC Lahore AirGradient PM2.5 sensor `14599816` at OpenAQ location `6125629`. The station listing identifies The Urban Unit as the site owner and lists CC BY 4.0. Eight local-date files account for the UTC boundaries of Oct 5–11, 2026. The comparison aligns hourly station values and CAMS concentration valid times in UTC after normalizing the unit spelling to µg/m³. It found **161 matched hours**, with mean CAMS-minus-station bias **−10.23 µg/m³**, mean absolute error **17.59 µg/m³**, and Pearson **r = 0.67**. [ARC Lahore station](https://explore.openaq.org/locations/6125629) · [OpenAQ public archive](https://docs.openaq.org/aws/about) · [OpenAQ time conventions](https://docs.openaq.org/using-the-api/dates-datetimes)

These pairs compare hourly station concentrations with the CAMS hourly output at the corresponding labels. The station and model use different spatial footprints and the stationary sensor represents one reporting site. CAMS uses three-hour native resolution. Station calibration, broader spatial coverage, and publication latency need further evidence. This comparison concerns PM2.5, while the modeled US AQI field combines pollutant sub-indices. [CAMS resolution and AQI definition](https://open-meteo.com/en/docs/air-quality-api)

## Historical and operational eligibility

Each of the six historical boundary probes returned 24 hours on December 1, 2024 or November 30, 2026. The operational GFS and CAMS endpoints each returned six requested hours on December 9, 2026. The historical and operational probes returned no per-value issue or availability timestamps. All 24 historical source windows lack such timestamps. Retrieval of a response establishes a latest possible availability time for that response only.

| Fields | Historical evidence | Operational comparison and target decision |
|---|---|---|
| Temperature, humidity, total precipitation, wind speed and bearing | ERA5 reanalysis in canonical units. ERA5 has a documented release lag. | GFS returned matching units, with different model and grid provenance. ERA5 values can be assessed as target proxies. Issue-time inputs need verified publication times. |
| Liquid rain and rain occurrence | ERA5 preceding-hour liquid rain in mm. Occurrence is derived with a provisional threshold. | GFS supplies forecast rain and precipitation probability as separate fields. Rain occurrence is the candidate target. An issue-time input from GFS still needs a verified run and availability time. |
| UV index | Archived GFS forecast output. | The operational endpoint exposes the same requested model and index. The stitched archive leaves lead and publication times unresolved. Independent evidence is needed to approve the archived series as a UV target proxy. |
| US AQI | Model-derived CAMS on the US AQI scale. | The operational endpoint has the same requested domain and scale. CAMS may be assessed as a model-derived target. One station and one pollutant leave station AQI validation open. |

An issue-time feature must be demonstrably available by the issue cutoff. A forecast input also needs an identified run initialized on or before its availability time. Retain valid times separately for target alignment. The model metadata service documents the distinction between initialization and publication. Stitched archives cannot establish these times for the sampled rows. [ERA5 archive](https://open-meteo.com/en/docs/historical-weather-api) · [Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) · [Open-Meteo model availability](https://open-meteo.com/en/docs/model-updates)

## Two-year acquisition estimate

December 1, 2024 through November 30, 2026 spans **17,520 expected UTC hours**. Reusing seven-day checkpoints across three historical products gives **315 base requests**. Extrapolating the nine fresh requests for the three new samples gives approximately **3.5 MB** of checkpoint JSON, **6.0 MB** of integrated JSON, and **5 minutes** of sequential elapsed time under the sampled conditions. The timing baseline was 8.6 seconds including startup and local work. Retries, throttling, provider revisions, and station exports can change these estimates.

The free endpoint is for non-commercial use. Open-Meteo publishes limits of 600 requests per minute, 5,000 per hour, 10,000 per day, and 300,000 per month. Larger requests may count as more than one call. Apply Open-Meteo and underlying source attribution for ERA5, GFS, and CAMS. The later full acquisition retained checkpoints and documented monthly coverage in the [full historical assessment](lahore-full-history.md). [Open-Meteo terms](https://open-meteo.com/en/terms) · [Request accounting](https://open-meteo.com/en/pricing) · [Data licensing](https://open-meteo.com/en/license)

## Reproduce the analysis

Install the optional plotting dependency with `python -m pip install -e '.[dev,analysis]'`. Use the activated Python environment from the repository root. The bounded sample commands use inclusive UTC dates.

```powershell
python -m atmosiq.cli backfill --start 2025-01-01 --end 2025-01-30 --checkpoint-dir artifacts/m2-live-cache --cache-only --output artifacts/lahore-history-2025-01.json
python -m atmosiq.cli backfill --start 2025-05-18 --end 2025-05-24 --checkpoint-dir artifacts/lahore-audit/premonsoon-cache --output artifacts/lahore-audit/premonsoon.json
python -m atmosiq.cli backfill --start 2026-07-12 --end 2026-07-18 --checkpoint-dir artifacts/lahore-audit/monsoon-cache --output artifacts/lahore-audit/monsoon.json
python -m atmosiq.cli backfill --start 2026-10-05 --end 2026-10-11 --checkpoint-dir artifacts/lahore-audit/postmonsoon-cache --output artifacts/lahore-audit/postmonsoon.json
python -m atmosiq.audit --sample winter=artifacts/lahore-history-2025-01.json --sample premonsoon=artifacts/lahore-audit/premonsoon.json --sample monsoon=artifacts/lahore-audit/monsoon.json --sample postmonsoon=artifacts/lahore-audit/postmonsoon.json --output artifacts/lahore-eda
```

The winter command reuses the January checkpoints. For a fresh download, omit `--cache-only` and choose a fresh checkpoint and output path. Add `--no-plots` for JSON and Markdown without the analysis extra. Add `--station-dir artifacts/lahore-station` for the paired comparison. The directory contains the OpenAQ public archive files for local dates `20261005` through `20261012` using `records/csv.gz/locationid=6125629/year=2026/month=10/location-6125629-YYYYMMDD.csv.gz`, and `cams-pm25.json` from the global CAMS Lahore API with `hourly=pm2_5`, the Oct 5–11 window, and GMT. Optional `--probes` and `--acquisition-log` inputs add the captured endpoint response metadata and timing/storage measurements to the generated report. The audit writes JSON, Markdown, and four PNG and SVG figures when station pairs are available. [OpenAQ archive format](https://docs.openaq.org/aws/about)

For `--probes`, supply an array with one item per bounded request. Record `name`, `url`, `retrieved_at_utc`, `first` and `last` UTC valid times, `nonnull` field counts including `time`, and `timing_keys` for any returned issue or availability fields. Record an `error` for failed requests. For `--acquisition-log`, supply `samples` (the labels of the fresh runs), `requests`, `cache_bytes`, `snapshot_bytes`, and `elapsed_seconds`, measured on those runs. The generated estimates scale the measured storage per sampled hour and elapsed time per base request.
