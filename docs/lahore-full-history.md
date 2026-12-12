# Lahore full historical assessment

The frozen backfill covers **December 1, 2024 through November 30, 2026 UTC**. It contains 17,520 unique hours and all nine fields for each hour. The dataset is suitable for retrospective exploratory analysis. Candidate target validity and historical issue-time inputs remain under review. [Tracking issue](https://github.com/ikramullahrumi/AtmosIQ/issues/6)

## Acquisition and integrity

| Source | Classification | Lahore-area grid | Received hours | Missing hours | Duplicate source rows |
|---|---|---|---:|---:|---:|
| Open-Meteo ERA5 weather | Reanalysis | 31.50° N, 74.25° E | 17,520 | 0 | 0 |
| Open-Meteo GFS Seamless UV | Archived forecast | 31.571754° N, 74.41406° E | 17,520 | 0 | 0 |
| Open-Meteo global CAMS US AQI | Modeled index | 31.50° N, 74.40001° E | 17,520 | 0 | 0 |

Temperature, relative humidity, total precipitation, liquid rain, wind speed, wind direction, UV, US AQI, and derived rain occurrence each had **17,520 usable values (100%)**. Every field had zero nulls, zero invalid values, and a longest gap of zero hours. The provider unit checks passed. The liquid-rain versus total-precipitation check found zero violations above its 0.1 mm tolerance. Valid zero values were preserved, including 16,039 zero-rain hours and 8,582 zero-UV hours.

- The acquisition completed on December 9, 2026 from 09:49:38 to 09:54:39 UTC. It reused **6 exact-match checkpoints** and issued **309 new requests**, with zero retries, for 315 checkpoints total. The request log records **301.38 seconds**. The busiest UTC clock minute had 97 acquisition attempts. Separately, three archived-run probes and one AQI component request supported the scientific review.
- The dataset is **5,451,059 bytes** and the checkpoint set is **3,544,306 bytes**. The schema version is **1**. The SHA-256 is `6eaeda665a54e30ada9d068639ad8561be5248dce1427f0c1d6eec15b422969b`. Cache-only replay reproduced the dataset bytes.
- Newly downloaded checkpoints record actual retrieval time. The six reused checkpoints retain unknown retrieval times. The manifest records acquisition times, location and grid coordinates, model identifiers, units, source definitions and attribution, field lineage, record counts, and the checksum. Retrieval time describes the download and carries no historical publication guarantee.

The run used the non-commercial free API. The existing retry policy backs off on eligible errors and pauses for provider delays outside its retry budget, preserving finished checkpoints. The offline interruption test verifies that completed checkpoints are reused, an earlier output survives a provider failure, and a resumed run produces a replayable snapshot. [Open-Meteo terms and quotas](https://open-meteo.com/en/terms)

## Exploratory analysis

- Temperature ranged from **3.0 to 45.8 °C**, with median **26.2 °C**. Relative humidity median was **70%**, wind speed median was **7.2 km/h**, and maximum UV index was **8.55**. Temperature and humidity had Pearson **r = −0.61**. Modeled AQI had exact-lag Pearson **r = 0.99 at one hour**, **0.76 at 24 hours**, and **0.50 at 168 hours**. Interpret hourly persistence in light of CAMS's coarser native resolution and AQI averaging windows.
- Calendar summaries use Asia/Karachi. The UTC range begins at 05:00 Lahore time on December 1, 2024 and ends at 04:00 on December 1, 2026. Boundary months retain their sampled hours and are flagged as partial. The report compares the 11 fully matched months in 2025 and 2026. During July–September, median temperature rose from **29.60 to 30.75 °C**, median modeled AQI rose from **132 to 158**, and ERA5 liquid rain fell from **543.5 to 195.7 mm** between the two sampled monsoons. These are two-season comparisons.
- Liquid rain totaled **1,159.2 mm**. At the provisional **0.1 mm** threshold, **1,481 hours (8.45%)** were events. At **0.2 mm**, the count fell to **928 (5.30%)** and at **1.0 mm** it fell to **321 (1.83%)**. The longest dry run was **1,118 hours**. The audit reports constant runs separately from missingness.
- Circular wind summaries excluded **136 hours** below the provisional calm cutoff of 1 km/h. The mean bearing was **25.9°** with a resultant length of **0.037**, indicating weak concentration around that overall direction. Use the season-level sectors and resultant lengths when interpreting wind patterns.

### Modeled AQI extremes

One nine-hour episode exceeded 500, from **May 22, 2025 at 21:00 UTC through May 23 at 05:00 UTC**. The peak was **542 at 23:00 UTC on May 22**. A targeted CAMS request matched the grid, the stored values, and the maximum of the six pollutant sub-indices at all nine hours. The highest component was the **PM10 sub-index** throughout. This verifies how the modeled index was assembled for the episode. The earlier 161-hour ARC Lahore comparison covers one PM2.5 sensor in a different period. Independent station confirmation of the extreme and validation of its use for alerts remain open. [Open-Meteo US AQI methodology](https://open-meteo.com/en/docs/air-quality-api#united-states-air-quality-index) · [Bounded station comparison](lahore-data-audit.md)

## Field eligibility and issue-time evidence

None of the **315 historical source windows** records a publication timestamp. The January 2025 GFS Seamless probe returned HTTP 400 for the requested run. The July 2026 GFS Seamless and January 2025 ECMWF IFS probes each returned 24 hours for the requested initialization time and supplied no publication time. ECMWF IFS is a separate model candidate. Run initialization and typical release lag do not establish when an individual historical response was available. [Archived forecast runs](https://open-meteo.com/en/docs/single-runs-api) · [Model availability metadata](https://open-meteo.com/en/docs/model-updates)

| Field | Historical input eligibility | Candidate target or evaluation role |
|---|---|---|
| Temperature, relative humidity, total precipitation, wind speed and wind direction | Retrospective-only for ERA5 as acquired. A live forecast feed with matching units still needs run and availability evidence. | ERA5 reanalysis proxies, subject to comparison with observations and a defined target cutoff. |
| Liquid rain and derived occurrence | Retrospective-only for the ERA5 values. Live precipitation probability is a separate forecast field. | Liquid rain and derived occurrence are candidate proxies. The 0.1 mm rule remains provisional. |
| UV index | Unresolved. The stitched GFS series lacks issue and publication times. | Archived forecast proxy requiring independent evaluation before selection. |
| US AQI | Retrospective-only for the CAMS values as acquired. Historical publication and equivalence to the live input need evidence. | Modeled US AQI candidate, with station-based overall AQI validation pending. |

For a future issue-time audit, preserve model initialization, valid time, and actual availability separately. Prefer archived release evidence tied to the specific run. A documented conservative lag requires validation before use. Record first-seen times prospectively for feeds with missing historical metadata. Keep unresolved fields outside the issue-time input set, and retain a separate target eligibility decision. The offline tests reject a missing publication time, a publication after the issue cutoff, and a run initialized after its asserted availability.

## Reproduce the local outputs

Run from the repository root in the activated Python environment on a local filesystem with hard-link support. Install the `analysis` extra for figures or pass `--no-plots` to the audit. A fresh download requires provider access. For a fresh acquisition over these dates, omit `--cache-only` and use a new checkpoint directory, output path, and request log. A backfill reuses existing checkpoints on restart and writes a provenance manifest beside its dataset. Use a separate output for each changed dataset or checkpoint generation. To replay the frozen Lahore checkpoints without requests, write the reconstruction and EDA outputs to new paths.

```powershell
python -m atmosiq.cli backfill --start 2024-12-01 --end 2026-11-30 --checkpoint-dir artifacts/lahore-full/checkpoints --cache-only --output artifacts/lahore-reconstruction/dataset.json --request-log artifacts/lahore-reconstruction/requests.tsv
python -m atmosiq.audit --history artifacts/lahore-reconstruction/dataset.json --checkpoints artifacts/lahore-full/checkpoints --request-log artifacts/lahore-reconstruction/requests.tsv --evidence artifacts/lahore-full/availability-probes.json --aqi-components artifacts/lahore-full/aqi-components.json --output artifacts/lahore-reconstruction/audit
```

The manifest binds the dataset checksum, requested coverage, coverage status, and each source request and checkpoint checksum to an acquisition ID. When every receipt time is known, acquisition completes at the latest checkpoint receipt. Assembly and later runs leave that cutoff unchanged. The optional request log records downloads and reuse separately for acquisition, resumption, reconstruction, replay, and verification. A failed run can leave reusable checkpoints or a dataset awaiting its manifest. Existing published evidence remains intact. Consumers require a matching manifest.

The original Lahore manifest remains usable for research. It attests to one successful request-bearing run for the frozen archive, ending at `2026-12-09T09:54:39.476309+00:00`. Readers ignore zero-request legacy runs and leave ambiguous evidence unresolved. A new reconstruction from the original checkpoints has six unknown receipt times, so its versioned manifest leaves completion unknown. Keep using the original manifest with the checksum-matched archive to reproduce the existing benchmarks. Acquisition evidence describes what was received, and provider publication times and retrospective proxy eligibility remain unchanged.

The evidence inputs are local. `availability-probes.json` records the January 15, 2025 and July 15, 2026 GFS Seamless requests and the January 15, 2025 ECMWF IFS request, all for 00:00 UTC at the configured Lahore coordinates. `aqi-components.json` is the global CAMS response for May 22–23, 2025 UTC with `us_aqi` and its six US pollutant sub-indices. Both evidence options can be omitted for basic EDA. The audit generates `manifest.json`, `report.json`, `report.md`, and figures in PNG and SVG. Data, checkpoints, request traces, and generated outputs stay under ignored `artifacts/`.
