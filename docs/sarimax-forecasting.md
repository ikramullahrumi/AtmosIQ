# Lahore SARIMAX forecasting

The reported historical results use `lahore-retrospective-v1`. The commands below run the [versioned scientific protocol](evaluation-protocol.md) and produce a separate generation.

This milestone fits the first forecasting family on the frozen proxy archive. It evaluates agreement with ERA5, CAMS and archived GFS products in the retrospective research track. Historical publication times, observed-outcome accuracy and verified operational performance remain unresolved. [Proxy policy and baselines](baseline-forecasting.md) · [Issue #12](https://github.com/ikramullahrumi/AtmosIQ/issues/12)

## Modeling and selection

Nine internal series cover all eight outputs. Every model uses deterministic Lahore-hour terms for the first two daily Fourier harmonics. A zero-difference model also includes a constant. There are no observed future environmental regressors. Daily seasonality keeps a compact state representation, with no seasonal AR or MA states in this run.

Training diagnostics report missingness, zero counts and distribution quantiles. ACF and PACF extend through lag 48. ADF and KPSS use up to 28 days from the longest contiguous training block. Stationarity and high lag-one autocorrelation can motivate a first-difference candidate, with differencing restricted to 0 or 1. These diagnostics guide the candidate designs. Rolling validation decides which fit to retain.

The timed pilot uses AQI, total precipitation and the sine component of wind direction. Its fits count toward the limit of three candidates per series and 27 overall. Each series tries compact AR, ARMA and Fourier regression with white-noise errors, subject to the pilot budget. Fourier regression is the simpler fallback when other fits fail. Optimizer iterations are capped at 55. A candidate needs optimizer convergence, finite fit statistics and complete screening-cohort predictions. Lowest screening mean squared error wins, with fewer parameters breaking ties. Screening uses June 1–7, 2026 UTC, with targets inside that interval. Wind component orders use component errors and the final bearing is scored circularly. Full validation includes the screening week, so its scores are development evidence.

## Output constraints

- **Total precipitation** retains zero observations and fits `log1p` amounts. Inverting a mean on the log scale can bias estimates on the original scale. The run assesses a residual smearing factor from the earlier three quarters of training and compares raw and corrected inverses on the remaining training residuals. Fit parameters use all training hours, so this comparison is a training diagnostic. The correction is used only if it lowers that error. Predictions have a zero lower bound. Wet and dry strata use total precipitation above zero and exactly zero respectively, distinct from the rain-event label.
- **Rain probability** uses the 0.1 mm liquid-rain event. The SARIMAX conditional mean is bounded to [0, 1] and treated as an approximate probability. Brier scores, clipping, and reliability bins show calibration against the archive. These checks do not establish calibrated operational probabilities.
- **Wind direction** uses separately fitted sine and cosine, with the bearing recovered using `atan2`. The training targets mask calm observations. A predicted speed below 1 km/h or an undefined vector leaves the direction missing. The report includes coverage and circular error scores.
- **Other outputs** enforce nonnegative AQI, UV and wind speed, humidity within 0–100%, and temperature at or above absolute zero. Modeled AQI values above 500 remain in the data. A solar-position constraint was considered for UV. This run uses the nonnegative bound and leaves nighttime behavior visible in validation pending a check of solar thresholds against the source product.

## Rolling validation and saved artifacts

The model parameters are fitted once on the 13,128-hour training partition. During validation, the filter assimilates one observation at its valid hour and emits the next in-partition horizons before assimilating another. Missing values advance the state without a measurement update. The forecast uses the fitted statsmodels state-space matrices and known Fourier regressors. Unit tests compare the update and forecast path directly against statsmodels for stationary and integrated specifications with missing observations.

The complete 2,208-hour validation partition uses the existing issue, valid-time, output and horizon keys. Targets crossing the validation boundary are masked. Final test records stay outside the fit, screening and scoring path. Chronological use of proxy valid times is a retrospective replay assumption. It does not establish historical issue-time publication.

The evaluator verifies every saved baseline key and reference against the frozen archive before comparing predictions. Common-key scores use keys where SARIMAX, climatology and persistence all have a prediction and target. Model-specific coverage remains visible. Error improvement is `100 × (baseline error − SARIMAX error) / baseline error`, calculated for RMSE or rain Brier score. The report includes MAE, R² and circular R², per-horizon counts, and equal-weight averages over horizons with defined scores. [Evaluation formulas](baseline-forecasting.md)

## Validation results

All 27 candidate fits converged in 1–23 iterations with finite results and zero optimizer warnings. The three pilot fits are included. The pilot projected 11 minutes 16 seconds. The completed run took **7 minutes 53 seconds**, including 6 minutes 44 seconds of fitting, 1.8 seconds for validation filtering and an initial reload check, and 59.4 seconds for scoring and writing validation predictions. The serialized model is 17,230 bytes.

Training diagnostics found strong daily correlations for UV (lag-24 ACF 0.965), temperature (0.847) and humidity (0.796), and weak daily correlation for total precipitation (0.040). ADF and KPSS both indicated possible nonstationarity for the sine component of wind direction. Its lag-one correlation fell short of the prespecified differencing criterion. The other series also fell short of the joint criterion, so the selected orders all use `d=0`. Training contains 12,019 zero total-precipitation observations and 93 masked wind-direction hours. Individual statistics, diagnostic windows and warnings are in the validation artifact.

Scores below are equal-weight horizon averages on identical keys across all three models. All rows use RMSE except rain probability, which uses Brier score. Wind direction uses wrapped RMSE in degrees.

| Output | Selected order | SARIMAX | Climatology | Persistence | Improvement vs climatology / persistence |
|---|---|---:|---:|---:|---:|
| US AQI | (0, 0, 0) | 32.118 | 35.979 | 35.058 | +10.7% / +8.4% |
| Temperature | (1, 0, 1) | 2.616 | 2.570 | 2.173 | −1.8% / −20.4% |
| Total precipitation | (1, 0, 0) | 0.466 | 0.538 | 0.561 | +13.4% / +16.9% |
| Rain probability | (1, 0, 1) | 0.1107 | 0.1258 | 0.1485 | +12.0% / +25.4% |
| Humidity | (1, 0, 0) | 8.282 | 10.285 | 7.786 | +19.5% / −6.4% |
| UV index | (1, 0, 0) | 1.194 | 0.873 | 0.841 | −36.7% / −41.9% |
| Wind speed | (1, 0, 1) | 3.547 | 3.918 | 4.766 | +9.5% / +25.6% |
| Wind direction | Sine (1, 0, 0), cosine (1, 0, 1) | 71.983 | 75.807 | 73.068 | +5.0% / +1.5% |

Seven outputs had 52,692 common keys each across the horizons. Direction had 51,704 common keys, including 2,162 at +1 and 2,143 at +24. SARIMAX emitted 421,530 of 421,536 in-bound prediction keys, with six missing wind bearings. Direction baseline scores in this table reflect the same three-model cohort.

SARIMAX RMSE on wet precipitation keys was 1.251 mm versus 1.212 mm for climatology, while dry RMSE was 0.054 mm versus 0.321 mm. The tested training smearing factor of 1.0093 slightly increased RMSE from 0.16827 to 0.16851 mm on the training assessment, so the run kept the raw inverse. The output constraints adjusted 849 precipitation, 734 rain-probability, 700 humidity and 10,850 UV predictions. Other scalar bounds did not change predictions. Rain probabilities in the [0.10, 0.20) bin averaged 0.122 against an archive event frequency of 0.210. The weighted absolute calibration gap across the reported bins was 0.043.

## Fit and evaluate a new generation

Use Python 3.13 with the `forecast` extra, the frozen archive and a [verified baseline generation](benchmark-artifacts.md). The benchmark used one BLAS thread. This command fits and evaluates offline. Pass the baseline generation produced under the same protocol and pin its ID with `--baseline-id`.

Run from the repository root in the activated Python environment. In POSIX shells, replace the PowerShell environment assignments with `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and use a backslash for line continuation.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m atmosiq.sarimax_report `
    --history artifacts/lahore-full/dataset.json `
    --manifest artifacts/lahore-full/audit/manifest.json `
    --baselines artifacts/scientific-v2/baselines --output-dir artifacts/scientific-v2/sarimax
```

The published generation contains `model.json`, `validation.json` and `validation-predictions.csv.gz`. The JSON model stores parameters, state and covariance, deterministic regressor configuration, transformations, the archive checksum, source eligibility, and dependency versions. New runs compare reloaded and in-memory forecasts across all validation origins and horizons. The validation report includes diagnostic results, fit warnings, convergence and iteration counts, timing and artifact size. This advances R08–R13, R37, R39 and R44. Hosted training, registry registration and production scheduling remain pending.
