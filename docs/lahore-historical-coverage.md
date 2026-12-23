# Lahore historical coverage report

The first bounded multi-source backfill covers January 1 through January 30, 2025 UTC. It retrieved 720 of 720 hours from each source. All 720 integrated rows had values for all nine output fields. The first valid time was `2025-01-01T00:00:00Z` and the last was `2025-01-30T23:00:00Z`.

## Coverage and provenance

The request location was 31.5204° N, 74.3587° E. Each source used its own grid cell, shown below. The cells were consistent across the five sampled windows per source.

| Source | Classification | Grid coordinates | Expected hours | Retrieved hours | Missing timestamps | Duplicate rows |
|---|---|---|---:|---:|---:|---:|
| Open-Meteo ERA5 archive | Gridded reanalysis | 31.50° N, 74.25° E | 720 | 720 | 0 | 0 |
| Open-Meteo historical GFS UV | Archived model forecast | 31.571754° N, 74.41406° E | 720 | 720 | 0 | 0 |
| Open-Meteo global CAMS US AQI | Index derived from modeled atmospheric composition | 31.50° N, 74.40001° E | 720 | 720 | 0 | 0 |

| Field | Unit | Non-null hours | Null values in retrieved hours | Coverage |
|---|---|---:|---:|---:|
| Temperature at 2 m | °C | 720 | 0 | 100% |
| Relative humidity at 2 m | % | 720 | 0 | 100% |
| Total precipitation | mm | 720 | 0 | 100% |
| Liquid rain | mm | 720 | 0 | 100% |
| Wind speed at 10 m | km/h | 720 | 0 | 100% |
| Wind direction at 10 m | Degrees | 720 | 0 | 100% |
| UV index | Dimensionless | 720 | 0 | 100% |
| US AQI | US AQI scale | 720 | 0 | 100% |
| Rain event | Binary | 720 | 0 | 100% |

Rows join on the exact UTC valid time. Each column has one declared source. The snapshot keeps all expected hours, uses `null` for missing values, and records absent timestamps separately from nulls reported by a source. The backfill performs no imputation. Liquid rain and total precipitation refer to the preceding hour. The provisional rain-event rule is liquid rain of at least 0.1 mm, with a missing event label when liquid rain is missing. The sample contained 28 rain-event hours and 692 non-event hours.

## Historical and operational use

- **ERA5 weather.** The archive documents global hourly coverage from 1940 and a five-day release delay. ERA5 is a candidate for historical weather and rain-event targets after validation. An operational pipeline needs a timely source with availability evidence. [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- **GFS UV.** The selected historical forecast product provides an hourly valid-time series assembled from successive model runs. Open-Meteo describes archive coverage as model-dependent, starting around 2021–2022. GFS updates every six hours. This response lacks per-row issue and publication times. For operational forecasts, evaluate a run-level feed and establish actual availability before using its output as an input. [Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) · [GFS API](https://open-meteo.com/en/docs/gfs-api) · [Model availability](https://open-meteo.com/en/docs/model-updates)
- **CAMS AQI.** Global CAMS is documented from August 2022, updates every 12 hours, and has three-hour native resolution. The endpoint returns hourly US AQI derived from modeled pollutants. Hourly output coverage is different from the number of independent native model values. Per-row issue and availability times are absent. Station agreement and the choice of an AQI target require assessment. [Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- **Measured alternatives.** OpenAQ lists the ARC Lahore station, with AirGradient PM2.5 readings under CC BY 4.0 and a reporting start after this sample window. Full station coverage, missingness, and publication latency remain to be measured through authorized station queries. A PM2.5 measurement is a concentration. Deriving US AQI requires the appropriate pollutant-specific averaging and conversion. AQICN is also a candidate for station comparisons, subject to token access, historical access, and its redistribution terms. [ARC Lahore](https://explore.openaq.org/locations/6125629) · [OpenAQ measurements](https://docs.openaq.org/resources/measurements) · [AQICN API terms](https://aqicn.org/api/)

The three sampled API products share Open-Meteo's non-commercial free endpoint limits. The published limits are 600 requests per minute, 5,000 per hour, 10,000 per day, and 300,000 per month. Long or wide queries can count as multiple requests. Attribute Open-Meteo and the original data providers, including Copernicus for ERA5 and CAMS and NOAA for GFS, under the applicable source terms. [Open-Meteo terms](https://open-meteo.com/en/terms) · [Request accounting](https://open-meteo.com/en/pricing) · [Data licensing](https://open-meteo.com/en/license)

Complete coverage in this sample establishes alignment for the tested period. Before training, evaluate longer and seasonal windows, compare modeled proxies with station evidence where obtainable, and establish what was available at each forecast issue time. The snapshot leaves unknown availability and issue times as `null`. Valid times identify the hour a value describes and carry no publication-time guarantee.

## Reproduce the sample

Use the README's installation steps and run these commands from the repository root:

```powershell
\.venv\Scripts\python.exe -m atmosiq.cli backfill --start 2025-01-01 --end 2025-01-30 --checkpoint-dir artifacts/m2-live-cache --output artifacts/lahore-history-2025-01.json
\.venv\Scripts\python.exe -m atmosiq.cli backfill --start 2025-01-01 --end 2025-01-30 --checkpoint-dir artifacts/m2-live-cache --cache-only --output artifacts/lahore-history-2025-01-replay.json
```

The live run saved 15 validated responses. The offline replay generated byte-identical JSON with SHA-256 `6f5edebc93b031905b5deb35b09bb9fc6e93c4bf97da6e24be8eed1a94f31603`. Future live downloads can differ if a provider revises historical data. The generated datasets and checkpoints are local artifacts, and the JSON snapshot contains the full coverage and provenance report.
