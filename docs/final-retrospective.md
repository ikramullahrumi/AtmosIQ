# Final retrospective evaluation

The final partition of the [scientific v2 protocol](evaluation-protocol.md) remains
sealed. The evaluation will use September 1, 2026 at 00:00 UTC to December 1, 2026
at 00:00 UTC, with the end exclusive. This is 91 days and 2,184 hourly slots. Origins
begin at the partition start. The last admissible origin for each horizon is one
hour before the exclusive end minus that horizon. The existing key generator
provisions 52,116 keys per output and 416,928 across the eight outputs. Eligibility
and scored counts are determined at evaluation time.

## Preregistered portfolio

| Output | Frozen forecaster |
| --- | --- |
| US AQI | Random Forest |
| Temperature | Persistence |
| Precipitation | Random Forest |
| Rain probability | LSTM |
| Relative humidity | Persistence |
| UV index | LSTM |
| Wind speed | SARIMAX |
| Wind direction | Persistence |

The plan pins comparison 8e7d3f36ee679c9b102800c778206df209e37b0ff6598e0d9d3b114331130297,
all four v2 generations, their archive bindings and checksums, model routing, and
evaluation rules. Creating this plan reads comparison metadata and results from
the development period. It does not open the archive.

~~~powershell
.venv/Scripts/python.exe -m atmosiq.final_evaluation --comparison artifacts/model-selection/review --plan artifacts/final-retrospective/plan.json
~~~

The replay uses the saved estimator, imputer, scales, calibration and SARIMAX
state. Later observations can enter only as the clock reaches their valid time.
Forecast-time features are deterministic calendar and solar features. This is a
retrospective availability assumption. The archive does not establish publication
or acquisition at a historical issue time. Forecasts are scored against eligible
scientific v2 proxy targets, and both baselines use the same keys. If persistence
is the selected forecaster, its comparison against persistence is marked as identity.

The report preserves missing predictions, reports independent coverage and scores,
and calculates the comparative scores on the intersection for the portfolio and
both baselines. Its per-horizon, equal-horizon aggregate, and +24 results include
RMSE, MAE, R² where defined, rain Brier and reliability, balanced wet/dry MSE,
wet and dry RMSE, wrapped wind-direction errors, and deep-night UV compliance.
It excludes calm direction references and keeps undefined forecasts missing.
The final scores have no role in selecting, fitting, calibrating or promoting models.

## One-time execution

After separate approval to unseal, pass the reviewed implementation commit and the
preregistered plan identity to the supervisor.

~~~powershell
$approvedCommit = '<full implementation SHA approved for the final run>'
$planId = '15845ee4efa7c2a8e65a230ae7908c3712b7b53f4255d4dc1c439835d8f792bb'
.venv/Scripts/python.exe -u -m atmosiq.final_run --authorize-final-outcomes --approved-commit $approvedCommit --plan artifacts/final-retrospective/plan.json --plan-id $planId
~~~

The supervisor requires synchronized develop, the approved commit in its ancestry,
and matching implementation files and plan. It reserves a single attempt and starts
an isolated worker that verifies the parent generations before opening the archive.
The worker retains logs and writes to staging. The supervisor verifies ordered
prediction keys and checksums before atomically renaming staging to the completed
generation. An interruption or verification failure leaves the reserved attempt and
diagnostics in place. Any recovery decision requires review of that evidence.

The proposed ceiling is 30 minutes and 2 GiB of sampled process memory with two
CPU threads. The earlier full-output Random Forest cost fixture measured 594 ms at
one origin. This run batches only the two selected forest outputs. The frozen
LSTM inference, a single rolling SARIMAX channel, scoring, checksums and publication
also fit inside the proposed budget with headroom, subject to execution measurement.

## Hosted handoff

The owner will need to confirm the Hopsworks project, host if required, and compatible
client version. Provision the API key in the execution environment's secret store.
Use feature-store project access for a bounded schema, duplicate-write and readback
smoke test. Verify primary keys, UTC event and acquisition fields, snapshot cutoffs,
and repeatability before authorizing a larger load. Grant separate registry access
for bounded candidate registration and checksum-verified download. Promotion requires
a separate recorded decision. Confirm storage and job quotas and test the existing
store extra in an isolated environment before adding it to the inference runtime.

See the [hosted smoke-test contract](forecasting-data.md) and the
[Hopsworks connection reference](https://docs.hopsworks.ai/feature-store-api/latest/generated/api/connection_api/).
