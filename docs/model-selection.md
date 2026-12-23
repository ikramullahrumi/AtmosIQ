# Model selection and explanations

The comparison uses the June 15–August 31, 2026 internal retrospective interval of
[scientific v2](evaluation-protocol.md). The September–November forecast evaluation
stays sealed. The evidence includes previously inspected proxy targets.
Modeled composite US AQI still needs suitable independent validation.

## Reproduce the comparison

~~~powershell
python -m atmosiq.model_selection --output-dir artifacts/model-selection/review
~~~

The command resolves and validates four immutable generations, their parent links,
checksums, protocol, archive and acquisition identities. It matches inherited forecasts
and targets to their originals. The manifest binds the report and the ordered common cohort.
Of 357,024 provisioned keys, 356,592 have eligible targets and 356,184 are paired across
all five models. The report includes every horizon, dedicated +24 results, equal-horizon
aggregates, coverage, rain reliability bins, wet/dry precipitation, and physical checks.
Calibration error is the count-weighted absolute reliability-bin gap within each horizon,
then averaged across defined horizons. Wind direction uses wrapped errors and circular R².

## Provisional selection

Persistence starts as the incumbent. A challenger needs a strictly better aggregate
score and must match or improve the +24 score on the same primary metric. Each
challenger must forecast every eligible key. This conservative challenger rule leaves
the exact five-model matched cohort intact and preserves undefined directions as
missing. The decision records give coverage, physical checks and rejection reasons.
Among qualifying challengers, the lowest aggregate error wins. Exact challenger ties
follow the fixed order in the manifest.

Precipitation uses balanced wet/dry squared error within each horizon and needs both
strata at each horizon. Wet-hour RMSE must also match or improve the incumbent overall
and at +24. Rain uses Brier with a required reliability report. The policy sets no new
minimum-gain or calibration cutoff. UV must be zero in deep night. Wind direction
uses the shared calm-reference policy. Operational feasibility remains unverified and
needs prospective validation before promotion.

| Output | Provisional recommendation | Aggregate | +24 | Reason |
| --- | --- | ---: | ---: | --- |
| US AQI | Random Forest | 22.434 | 26.786 | Lowest aggregate and +24 RMSE, subject to proxy limitations |
| Temperature | Persistence | 1.935 | 1.938 | Best aggregate score |
| Precipitation | Random Forest | 0.729 | 0.764 | Lowest balanced error and stronger wet-hour performance |
| Rain probability | LSTM | 0.11355 | 0.11603 | Lowest Brier at aggregate and +24; calibration gaps remain |
| Humidity | Persistence | 7.343 | 7.344 | Random Forest improves aggregate RMSE but regresses at +24 |
| UV index | LSTM | 0.857 | 0.845 | Lowest aggregate and +24 RMSE and zero positive deep-night UV |
| Wind speed | SARIMAX | 3.242 | 3.481 | Lowest aggregate and +24 RMSE |
| Wind direction | Persistence | 71.933 | 71.802 | Random Forest's aggregate gain does not hold at +24 |

SARIMAX uses nonseasonal ARIMA orders and two daily Fourier harmonics. The report
extracts each channel's fitted coefficients and original residual diagnostics.
Persistence reads the same-hour prior-day value as of forecast origin. Climatology
uses fitting-only month/hour, hour, and fitting-wide fallback groups.

Scores are RMSE except for precipitation (balanced wet/dry MSE in mm²), rain
probability (Brier), and wind direction (wrapped RMSE in degrees). For humidity,
Random Forest scores 7.295 RMSE in aggregate and 7.713 at +24. Persistence retains
the recommendation on the +24 safeguard.

## Local inference cost

~~~powershell
python -m atmosiq.model_cost --model lstm --history artifacts/lahore-full/dataset.json --manifest artifacts/lahore-full/audit/manifest.json
~~~

Run each model in a fresh process on the same CPU. The fixed origin is July 7, 2026
at 12:00 UTC. The replay checks 192 forecast keys against the frozen benchmark.
It separates model deserialization, feature or filter setup, and 20 warm inferences
after three warmups. Process peak memory includes libraries and fixture data.
Deserialization after checksum verification may benefit from the OS file cache.
The comparison records serialized bytes and pinned dependencies.

Persistence requires up to 24 hours of eligible input and has no model to load or
refit. Climatology rebuilds its fitting-only groups. SARIMAX needs the fitting-end
filter prior and subsequent hourly observations. Forest needs the saved imputer and
ordered lag and rolling features. LSTM needs 48 hourly inputs plus fitted scalers.
Retraining would repeat channel-wise SARIMAX optimization, pooled forest candidate
screening, or the fixed two-candidate neural plan. The fixture performs no refitting.

## Explanation experiment

Install the optional explain extra alongside forecast, forest and lstm. This
experiment is prepared for separate execution approval after integration.

~~~powershell
python -m atmosiq.explain --history artifacts/lahore-full/dataset.json --manifest artifacts/lahore-full/audit/manifest.json --comparison artifacts/model-selection/review --comparison-id 8e7d3f36ee679c9b102800c778206df209e37b0ff6598e0d9d3b114331130297 --output-dir artifacts/model-selection/explanations
~~~

The plan fixes June 15, July 7, August 1, and August 28 at 12:00 UTC and three horizons
(+1, +12, +24). It uses CPU, two Torch threads, a 30-minute watchdog and a 2 GiB
sampled process-memory ceiling. The worker requires a fresh output directory.
The worker checks the frozen comparison identity, its report digest and its generation
bindings before opening model files. It uses the pinned models without refitting or a
full-archive explanation sweep.

- TreeSHAP explains AQI, precipitation and rain on 12 schema-ordered imputed rows
  per output. Fitted tree paths supply the background. Precipitation reports raw
  amount or separate wet-probability and conditional-amount components, depending
  on the estimator. Rain explains positive-class probability before calibration.
  Contributions are checked for additivity in the stated estimator units.
- Integrated Gradients tests raw AQI, rain logits and UV for four sequences per
  output and horizon (36 explanations). Its history baseline is the fitting median
  with missingness and presence masks held fixed. Its decoder baseline is zero, a
  synthetic reference. The artifact separates the 48 history positions from the
  selected horizon's decoder features and records signed values and mean absolute
  contributions. The 64- and 128-step estimates must converge, and their sum is
  checked against the raw output change. Failed checks withhold the attribution.
  The results describe model sensitivity before calibration, clipping and inverse
  preprocessing. They do not establish causal relationships.

Fixtures test feature alignment, determinism and numerical consistency. Full
explanation execution and dashboard integration remain pending. This work advances
R11, R12, R13, R28, R31, and R39. Hosted registry and dashboard acceptance remain separate.
