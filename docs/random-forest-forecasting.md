# Lahore Random Forest forecasting

The reported historical results use `lahore-retrospective-v1`. The commands below run the [versioned scientific protocol](evaluation-protocol.md) and produce a separate generation.

This milestone evaluates all eight outputs at horizons +1 through +24 under the retrospective proxy-target policy. Forecast accuracy here measures agreement with archived ERA5, CAMS and GFS products. Historical publication times, independent target validation and verified operational performance remain unresolved. [Proxy policy and baselines](baseline-forecasting.md) · [SARIMAX benchmarks](sarimax-forecasting.md) · [Issue #14](https://github.com/ikramullahrumi/AtmosIQ/issues/14)

## Features and forecast design

Each pooled forest predicts a target directly from a causal origin row, the horizon and deterministic target-time features. There is one fitted forest per output, with separate occurrence and intensity forests only for the optional precipitation challenger. The wind-direction forest jointly predicts sine and cosine. The model decodes bearings with `atan2` and masks weak vectors or predicted speeds below 1 km/h. The training archive already masks calm bearings.

The explicit archive feature path reuses the existing validity checks, bounded causal carry, 1/3/24-hour lags, 6/24-hour trailing means, one-hour changes and missingness flags. It adds humidity-temperature, humidity-wind and wind-adjusted-AQI interactions. Only archived values valid at or before the origin enter environmental features. Publication availability stays unknown, and the verified feature path retains its acquisition and publication checks. The training archive provides the fitted medians. The feature list is fixed in advance, with no validation-fitted selection. The versioned feature schema records feature order, units, groups, sources and availability.

Target features include daily and annual calendar encodings and solar elevation from the configured Lahore location and UTC valid time. The deep-night rule requires solar elevation at or below −6° at both ends of the preceding hour. It applies a zero UV prediction only if every eligible deep-night training reference is zero. Daylight uses elevation at or above zero, and twilight covers the interval outside the daylight and deep-night definitions. These are deterministic features. The same physical bounds used by the archive policy constrain predictions, with no upper AQI cap. [NOAA solar position equations](https://gml.noaa.gov/grad/solcalc/solareqns.PDF)

## Sampling, pilot and calibration

Training keys are allocated evenly across the 24 horizons with a fixed seed. Within each horizon, sampling retains at least one key from each observed stratum defined by local month, total-precipitation presence, temperature band and AQI band. Remaining rows are sampled proportionally. These strata use training values only and never enter the predictor matrix. This preserves rare wet and high-AQI conditions along with dry hours and seasonal coverage. Calibration and validation retain all their eligible keys and natural event prevalence.

The pilot compares pooled temperature, total precipitation and rain models with separate fits at +1, +6 and +24. Each specialist trains on the same keys at its horizon as its pooled counterpart. Candidate screening uses June 1–14, 2026 UTC, with targets inside the screen window. The pilot records scores, elapsed fit time, model sizes and peak process memory. A runtime projection can reduce later sample sizes and restrict the search to one configuration. The check preserves all required outputs and horizons. Fits and inference use two forest workers.

Rain classification uses the provisional 0.1 mm liquid-rain event. Sigmoid calibration fits only on the final 28 days of the training partition. The classifier's origin window ends 24 hours before that block, and its targets stay outside the calibration block. Raw and calibrated probabilities compete on the validation screening window. Reliability bins and Brier scores cover the full validation period. Total precipitation keeps genuine zeros, uses a nonnegative regressor, and treats values greater than zero as the occurrence event for its two-stage challenger. The challenger multiplies occurrence probability by estimated positive amount. It competes on screening error and reports wet- and dry-hour validation results.

## Evaluation

The offline report verifies that the saved SARIMAX benchmark bundle matches the archive checksum, policy, partitions and track. Every saved climatology, persistence and SARIMAX validation key and target is checked against the archive before comparison. The report scores all four models on a common cohort and publishes standalone coverage separately. It reports per-horizon RMSE, MAE, R², rain Brier and wrapped wind-direction scores, and equal-weight aggregates for +1–6, +7–12 and +13–24. Final test records stay outside the fit, feature and evaluation paths. The full validation set includes the screening period, so these results remain development evidence.

## Pilot and validation results

The pilot used 12 of the 27 total forest fits. Pooled candidates were smaller than the combined specialist artifacts extrapolated from three horizons, with mixed fit-time estimates across series. Retaining the pooled design keeps one model per output and gives the widest training coverage within the fit budget. It won five of nine comparisons. The +1 temperature specialist and all three rain specialists led their pilot comparisons. Those results leave room to revisit specialist models selectively.

| Pilot output and score | +1 pooled / separate | +6 pooled / separate | +24 pooled / separate | Pooled fit / three separate fits |
|---|---:|---:|---:|---:|
| Temperature RMSE | 1.786 / 1.132 | 2.028 / 2.225 | 2.861 / 2.983 | 34.9 s / 3.1 s |
| Total precipitation RMSE | 0.137 / 0.169 | 0.140 / 0.194 | 0.142 / 0.156 | 29.4 s / 4.3 s |
| Rain Brier | 0.0300 / 0.0278 | 0.0317 / 0.0307 | 0.0348 / 0.0337 | 45.5 s / 5.4 s |

Each pooled training sample used 60,000 keys, with 2,500 at each horizon, all 12 calendar months, 96 keys with modeled AQI at least 500 and between 5,563 and 5,713 wet keys. The separate pilot fits used 2,500 keys each. The compact configuration uses 36 trees, depth 11, a minimum leaf of 20 and feature fraction 0.50. The wider configuration uses 64 trees, depth 15, a minimum leaf of 12 and feature fraction 0.65. AQI, temperature, rain probability and wind speed selected the wider configuration. Humidity, UV and wind direction selected compact models, and the selected two-stage precipitation model uses compact forests for both stages.

All 27 fits were within the 38-fit budget. Fitting took 13m 43s and the end-to-end run took 17m 27s. Peak RSS was 239 MiB through the pilot and 344 MiB for the complete run. The model artifact is 23,665,187 bytes. Reload reproduced all 421,536 validation keys without refitting. Artifact checksums and validation-only timestamps were verified independently.

The table shows equal-weight horizon scores on identical keys across all four models. Seven outputs had 52,692 common keys each and wind direction had 51,704. Random Forest emitted all 421,536 expected predictions.

| Output | Random Forest | Climatology | Persistence | SARIMAX | Improvement vs strongest benchmark |
|---|---:|---:|---:|---:|---:|
| US AQI RMSE | 23.043 | 35.979 | 35.058 | 32.118 | +28.3% |
| Temperature RMSE, °C | 2.054 | 2.570 | 2.173 | 2.616 | +5.5% |
| Total precipitation RMSE, mm | 0.459 | 0.538 | 0.561 | 0.466 | +1.6% |
| Rain probability Brier | 0.1077 | 0.1258 | 0.1485 | 0.1107 | +2.7% |
| Humidity RMSE, percentage points | 7.149 | 10.285 | 7.786 | 8.282 | +8.2% |
| UV index RMSE | 0.8575 | 0.8733 | 0.8409 | 1.1935 | −2.0% |
| Wind speed RMSE, km/h | 3.777 | 3.918 | 4.766 | 3.547 | −6.5% |
| Direction wrapped RMSE, ° | 69.515 | 75.807 | 73.068 | 71.983 | +3.4% |

- **Precipitation.** Screening selected the two-stage model. It reduced pooled validation RMSE from 0.462 to 0.459 mm against the single forest. It also raised its wet-hour RMSE from 1.172 to 1.182 mm. On the matched benchmark keys, wet-hour RMSE was 1.182 mm versus 1.251 mm for SARIMAX, and dry-hour RMSE was 0.150 mm versus 0.054 mm.
- **Rain.** The sigmoid was fitted on 15,828 held-back training keys with 3.11% event prevalence. Validation screening selected it. Full-validation pooled Brier fell from 0.1171 to 0.1077 and the weighted absolute reliability gap fell from 0.0869 to 0.0376 against archive labels.
- **UV.** All 5,541 eligible deep-night training hours had zero UV, enabling the deterministic rule. It adjusted 24 predictions and left zero positive forecasts on 18,180 deep-night validation keys, where SARIMAX produced 12,027 positives under the same definition. Persistence retained lower overall and daylight UV RMSE. No bound adjustments or direction omissions occurred on the other outputs.

Ruff, Git whitespace checks and all 73 tests passed. The local reload test emitted a non-blocking Joblib deprecation warning for setting NumPy array shape under NumPy 2.5. Reload predictions and artifact hashes verified successfully.

## Fit and evaluate a new generation

Use Python 3.13 with the `forest` extra, the preserved archive and a [verified SARIMAX generation](benchmark-artifacts.md). Pass the SARIMAX generation produced under the same protocol and pin its ID with `--benchmark-id`. This command runs offline with the default cap of 60,000 pooled rows per output. An explicit `--rows` override remains bounded by 120,000.

Run from the repository root in the activated Python environment. In POSIX shells, replace the PowerShell environment assignments with `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and use a backslash for line continuation.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m atmosiq.forest_report `
    --history artifacts/lahore-full/dataset.json `
    --manifest artifacts/lahore-full/audit/manifest.json `
    --benchmarks artifacts/scientific-v2/sarimax --output-dir artifacts/scientific-v2/random-forest
```

The published generation contains the serialized `model.joblib`, `validation.json` and `validation-predictions.csv.gz`. The report includes configuration, feature schema, dependency versions, archive and artifact SHA-256 checksums, chronological boundaries and reload evidence. The model bundle keeps the imputers, ordered feature names and fitted tree estimators for future SHAP TreeExplainer use. Explain the underlying classifier separately from the calibrated probability. Feature importance measures model behavior and does not establish causation. Joblib artifacts should be loaded only from the trusted run. [TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) · [Model persistence](https://scikit-learn.org/stable/model_persistence.html)

The milestone advances R04, R08–R13, R37, R39, R44 and R45. The bundle retains the inputs needed for future SHAP integration. R28 and the explanation subsystem remain pending, alongside hosted registration and production scheduling.
