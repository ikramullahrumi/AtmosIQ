# Operational infrastructure

The service uses the frozen scientific v2 routing as a candidate portfolio. The
accepted final retrospective generation remains b939822641f6d945cc8d856976392ab2ca2ff8a2c1e19874f4bb271ecc23712f.
It supplies evaluation evidence. LSTM UV trailed both baselines, and LSTM rain
probability trailed climatology on Brier. These held-out results do not drive
routing or promotion. Qualified operational accuracy and independent composite
AQI validation remain open.

## Capture eligibility and forecasts

The operational capture group stores location, source, field, valid time,
acquisition time and issue hour as its key, with UTC evidence and a capture ID.
A bounded event-time query also filters by acquisition and publication evidence
at the independent request cutoff. The engineered group retains its existing
verified schema. Fitting labels stay separate from these inputs.

An issue specifies Lahore, a UTC hour, a cutoff within that hour and a routing
identity. Saved candidates produce eight outputs across +1 through +24. Each
result identifies the version, valid time, value, unit, status and opaque input
provenance. A calm wind bearing remains undefined. Missing, stale and
incompatible inputs are explicit.

| Candidate | Required inputs | Current capture limitation |
| --- | --- | --- |
| Persistence | A verified previous-day valid-time value. A wind bearing needs speed from the same capture. | Thin history can leave prior-hour values unavailable. Past-valid provider values retain their source type. |
| Random Forest | Origin weather from the training-compatible ERA5 product, modeled CAMS AQI, and compatible lag, rolling and solar inputs. | Captured GFS weather cannot satisfy the ERA5 input contract. |
| LSTM | A 48-hour training-compatible weather sequence, compatible CAMS and GFS UV at the origin, saved missingness treatment and calibration. | The existing capture flow does not supply a verified ERA5 sequence. |
| SARIMAX | Eligible ERA5 wind speed through the issue, replayed from the pinned filter anchor. | A compatible operational state and continuous verified replay history are still needed. |

Provider fallback is opt-in per output. It requires a current-issue GFS or
CAMS capture by the cutoff. Provider precipitation probability is converted
from percent to a probability and retains provider provenance. It is a provider
forecast and has not been calibrated against the project rain threshold. Missing
provider fields stay unavailable. No archived proxy or substitute champion is used.

A synthetic replay with compatible inputs produced 192 rows from the saved
candidate routes, including persistence. The separate fixture using the actual
operational provider schema produced three persistence predictions and left 189
keys unavailable. Enabling fallback filled those 189 keys from the providers.
This fixture establishes the interface behavior. Trained-model compatibility with
prospective captures remains unresolved. Rows identify persistence and trained
models by their pinned generation. Provider fallbacks carry the provider model
identifier, acquisition cutoff, capture provenance and fallback reason.

## Packages, ledger and recovery

Use the forecasting environment to package the four generations once.

~~~powershell
.venv/Scripts/python.exe -m atmosiq.operations package
~~~

The packages include model files, schemas, runtime versions, fitting provenance,
development validation evidence and the routing and final-evaluation references.
Candidate registration uses content-addressed names and verifies a fresh download
against the frozen checksums and a fixed inference probe. The local routing
controller tests validation-based retention, explicit approval and rollback. Its
operational verification gate and separate authorization remain required before
promotion.

A local replay reads verified captures written by the existing collector.

~~~powershell
.venv/Scripts/python.exe -m atmosiq.operations forecast --issue $issueUtc --cutoff $cutoffUtc --portfolio-version $portfolio --captures artifacts/lahore-live --packages artifacts/operational-infrastructure/models --run-id $runId
~~~

The SQLite ledger keys rows by location, issue, output, horizon and portfolio
version. It verifies all 192 keys before marking an issue completed, including
documented undefined calm-wind bearings. A completed issue with any provider
fallback has degraded health and remains available by issue for readback. The
latest healthy issue lookup only selects completed issues backed by their routed
models, including designated persistence outputs. The CLI and hosted issue marker
expose health separately from completion. Pending, incomplete and failed attempts
also leave the latest healthy issue intact.
A completed replay reads the prior rows, and changed results for a completed key
are rejected. The typed state stores a version, run and issue identifiers,
feature and forecast references, checkpoint, alert, report and drift references,
and opaque failure and fallback codes. A separate process can reload the same
revision and continue. No LangGraph nodes are part of this milestone.

## Bounded hosted checks

Run the store extra on Python 3.13 in an isolated environment. The verified
combination is `hopsworks[python]==5.2.1`, `numpy==2.4.6` and `pandas==2.3.3`.
The SDK requires NumPy >=1.26.3,<2.5 and pandas <2.4. AtmosIQ's store extra
requires pandas >=2.2, while forecasting pins NumPy 2.5.5 and pandas 3.1.2.
A hosted capture export can be read using
the input-file option. Registry verification launches the original forecasting
interpreter for deterministic probes. Keep the deployment credentials in the
SDK runtime's secret store.

~~~powershell
$sdkPython = '<Python for the isolated store environment>'
$forecastPython = (Resolve-Path .venv/Scripts/python.exe).Path
& $sdkPython -m pip install '.[store]' 'numpy==2.4.6' 'pandas==2.3.3'
& $sdkPython -m pip check
& $sdkPython -m atmosiq.operations feature-smoke --capture $verifiedCapture --owner-confirmed
& $sdkPython -m atmosiq.operations registry-smoke --forecast-python $forecastPython --owner-confirmed
& $sdkPython -m atmosiq.operations ledger-smoke --issue $issueUtc --cutoff $cutoffUtc --portfolio-version $portfolio --owner-confirmed
~~~

The owner must confirm the project and host if needed, provision
HOPSWORKS_PROJECT and HOPSWORKS_API_KEY through the secret store, and verify
write, readback, registry permissions and available quota. The bounded smoke
checks cover one capture, one ledger issue, and at most four candidate packages
within 40 MiB. The ledger marker follows verified row readback. Hosted access,
versions and permissions remain unverified until those checks run.

| Requirement | Evidence and remaining scope |
| --- | --- |
| R05, R33, R37, R44 | Local feature schemas and cutoff filtering verified. Hosted readback and prospective availability qualification remain pending. |
| R13 | Packages, round-trip fixtures, validation safeguards and rollback verified locally. Hosted versions and promotion remain pending. |
| R16, R17 | Versioned state and the 192-key interface verified locally. LangGraph, compatible prospective inputs and downstream consumers remain pending. |
| R22, R23 | Forecast rows and interruption recovery verified locally. Hosted writes and agent call and drift records remain pending. |
| R38 | Secret values stay in the SDK connection and are removed from model probe child environments. SDK failure messages are sanitized. |

[Hopsworks feature group API](https://docs.hopsworks.ai/5.2/user_guides/fs/feature_group/create/)
[Hopsworks model registry API](https://docs.hopsworks.ai/5.2/python-api/hsml/model_registry/)
