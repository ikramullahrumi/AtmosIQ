# Lahore proxy targets and baseline forecasting

The reported historical results use `lahore-retrospective-v1`. The commands below run the [versioned scientific protocol](evaluation-protocol.md) and produce a separate generation.

The `lahore-proxy-v1` policy admits the checksum-matched historical products as research targets. The experiments estimate agreement with these products. Independent real-world accuracy remains unresolved. [Foundation report](forecasting-data.md) · [Issue #10](https://github.com/ikramullahrumi/AtmosIQ/issues/10)

## Eligibility and experiment tracks

| Prediction output | Frozen archive source | Target and independent validation limit |
|---|---|---|
| US AQI | CAMS Global via Open-Meteo | Modeled US AQI index. Single-site PM2.5 agreement cannot validate the composite index. |
| Air temperature | ERA5 via Open-Meteo | Grid reanalysis in °C. The available one-site comparison shows bias. |
| Total precipitation | ERA5 via Open-Meteo | Preceding-hour total in mm. Independent validation of amount is pending. |
| Rain probability | ERA5 liquid rain via Open-Meteo | Binary event at 0.1 mm or more over the preceding hour. Independent event validation is pending. |
| Relative humidity | ERA5 via Open-Meteo | Grid reanalysis in %. The available one-site comparison shows bias. |
| UV index | GFS Seamless via Open-Meteo | Stitched UV forecast index. Independent validation and precise run identity remain unresolved. |
| Wind speed | ERA5 via Open-Meteo | 10 m wind in km/h. Independent validation is pending. |
| Wind direction | ERA5 via Open-Meteo | 10 m bearing in degrees, normalized to [0, 360). Speeds below 1 km/h leave the direction undefined. Independent validation is pending. |

`validation.json` retains all available source-window provenance, including product identifiers and supplied version and timing fields. The acquisition manifest binds SHA-256 `6eaeda665a54e30ada9d068639ad8561be5248dce1427f0c1d6eec15b422969b` to the completed archive acquisition at 09:54:39 UTC on December 9, 2026. The frozen-archive cutoff defaults to that timestamp. Provider publication times and availability at the simulated historical cutoffs remain unresolved. The strict measured or validated target policy continues to admit zero labels in these partitions.

| Track | Predictor and target rules | Reported here |
|---|---|---|
| Retrospective research | Deterministic calendar inputs and archived predictors for valid times at or before the issue hour. Eligible archive targets carry the frozen-archive timing. | Validation results for both baselines. |
| Evidence-supported assumptions | Each non-calendar predictor needs an evidence reference and an availability rule satisfied by the actual issue cutoff. Keep approximate rules visible and test their sensitivity. | Unscored. No supported historical timing assumptions are established. |
| Verified operational | Each environmental predictor needs verified publication or acquisition evidence by the actual issue cutoff. Assess subsequent references by their fitting or scoring cutoff and retain their source type. | Unscored. The limited prospective pilot lies outside these splits. |

Calendar predictors are available in advance. Fitting them to archive proxies still produces a retrospective experiment. At +24, the prior-day persistence valid time equals the issue-hour anchor, so verified persistence requires an eligible version by the actual issue cutoff. Verified and assumption-based persistence retain a null prediction when the exact prior-day input is unavailable.

## Baselines and evaluation

Climatology gives each eligible training target valid hour one weight. The first reachable training outcome is one hour after the training boundary. The model groups by Lahore target month and hour, then falls back to target hour, then the training-wide estimate. Each group needs at least 10 samples under the default configuration. The estimate is a mean for scalar outputs, an empirical event frequency for rain probability, and the angle of the mean sine and cosine for wind direction. When the mean vector length is at most `1e-12`, the direction is undefined and the model tries the next fallback. If every fallback fails, it emits a null prediction.

Persistence uses `target_valid_time − 24 hours`, with no substitute for a missing input. It uses the prior binary liquid-rain event as a probability of 0 or 1 and the prior non-calm bearing for direction. Previously valid inputs can precede the current partition. Targets and all scored issue/valid-time pairs stay within the partition. The final test exposes eligibility counts only and has no scoring path in this CLI. Validation and test targets are excluded from climatology fitting.

Both baselines use shared keys of location, UTC issue hour, output and horizon. The valid time is issue hour plus horizon. The evaluator reports each model on every key with an eligible target and prediction. It also scores each model again on the intersection of those keys across models. Prediction coverage is nonmissing predictions divided by in-bound issue keys. Evaluation coverage is scored keys divided by eligible targets. A denominator of zero yields an undefined coverage value.

| Score | Formula and units |
|---|---|
| MAE and RMSE | `mean(abs(error))` and `sqrt(mean(error²))`. Use the output unit. For rain probabilities these are dimensionless probability errors. |
| R² | `1 − sum(error²) / sum((target − target_mean)²)` for scalar outputs. |
| Brier | `mean((probability − binary_event)²)`. A dimensionless score on [0, 1]. Probabilities must be finite and within [0, 1]. This evaluates probability error without a classification threshold. |
| Circular wind MAE and RMSE | Use wrapped errors `(prediction − target + 180) mod 360 − 180` in the MAE and RMSE formulas. The unit is degrees. |
| Circular R² | `1 − sum(wrapped_error²) / sum(wrapped_deviation_from_observed_circular_mean²)`. This is a dimensionless circular skill score. |

Empty cohorts have undefined scores. The R² scores also require at least two cases and nonzero observed variation. Circular R² additionally requires a defined observed circular mean and treats a wrapped squared deviation below `1e-20` as zero. The report records the reason alongside each null score. Aggregates give each defined horizon score equal weight within one output and report the number of defined horizons. There is no cross-output aggregate of incompatible units.

## Verified frozen-archive run

| Partition | Raw hours | Target counts at +1 / +24 per output except direction | Direction target counts | Persistence pairs per output except direction | Direction persistence pairs |
|---|---:|---:|---:|---:|---:|
| Train | 13,128 | 13,127 / 13,104 | 13,034 / 13,011 | 13,104 / 13,104 | 12,921 / 12,921 |
| Validation | 2,208 | 2,207 / 2,184 | 2,186 / 2,163 | 2,207 / 2,184 | 2,166 / 2,143 |
| Final test | 2,184 | 2,183 / 2,160 | 2,161 / 2,138 | 2,183 / 2,160 | 2,139 / 2,116 |

Validation contained 421,536 in-bound keys across all outputs and horizons. Climatology predicted all keys. Persistence lacked 504 predictions, all for wind direction where the prior bearing was absent or undefined. The report contains counts and scores for each output at all 24 horizons. This table shows the equal-weight paired validation averages.

| Output | Score | Climatology | Persistence |
|---|---|---:|---:|
| US AQI | RMSE | 35.979 | 35.058 |
| Temperature | RMSE | 2.570 | 2.173 |
| Precipitation | RMSE | 0.538 | 0.561 |
| Rain probability | Brier | 0.1258 | 0.1485 |
| Relative humidity | RMSE | 10.285 | 7.786 |
| UV | RMSE | 0.873 | 0.841 |
| Wind speed | RMSE | 3.918 | 4.766 |
| Wind direction | Wrapped RMSE | 75.811 | 73.075 |

## Fit and evaluate a new generation

Reuse the [preserved historical snapshot and acquisition manifest](lahore-full-history.md). The optional `--plot` flag uses the `analysis` extra. The pipeline works offline with the frozen archive and its original manifest. This command fits climatology, runs persistence, and publishes a new validation generation. To inspect or verify saved predictions, follow the [artifact guide](benchmark-artifacts.md).

In the activated Python environment, run from the repository root. The example below uses PowerShell.

```powershell
python -m atmosiq.baseline_report `
    --history artifacts/lahore-full/dataset.json `
    --manifest artifacts/lahore-full/audit/manifest.json `
    --output-dir artifacts/scientific-v2/baselines --plot
```

The published [benchmark generation](benchmark-artifacts.md) contains `climatology.json`, validation-only `validation-predictions.csv.gz`, `validation.json` and the optional `validation.png`. Both JSON artifacts record the checksum, policy version, split boundaries, experiment cutoff and model and evaluation configuration. The plot compares both baselines on paired validation keys across all horizons, with one panel per output. The work advances R08, R10–R12, R37, R39 and R44. Hosted storage and scheduling are pending.
