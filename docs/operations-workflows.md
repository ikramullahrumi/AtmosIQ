# Automated Lahore operations

The protected pipeline uses two independently hashed CPython 3.13 locks per
platform. Matching Windows and Linux workflows install them separately. The
forecast environments retain the established scientific pins and the CPU Torch
index. The store environments pin the SDK with NumPy 2.4.6 and pandas 2.3.3.
Use the matching platform lock and require hashes. The build dependency is
pinned separately and must be installed before the editable project.

The workflows use Node 24-compatible Actions releases. The existing
Joblib/NumPy deprecation warnings remain a dependency maintenance item.
Changing the scientific pins or reserializing the frozen models solely to
suppress those warnings is outside the current verified scope.

## Hourly execution

Start with the manual smoke and a dedicated Hopsworks Resources dataset. Set
the project and host in protected environment settings, and supply
HOPSWORKS_API_KEY through that environment's secret store. Prepare the dataset
directory for private captures and ledgers. Manual runs require owner
confirmation. Live wording additionally requires separate approval and the
GROQ_MODEL and GROQ_API_KEY settings. The SDK worker exchanges checked files
and never provides its credentials to the public snapshot.

Each Lahore UTC slot has separate immutable capture, checkpoint, handoff and
publication records. The previous 48 hours of verified captures and the most
recent ledger checkpoint are recovered in a new workspace. A completed old
capture can be processed after interruption. An elapsed slot without an
original verified capture is classified as missed and is never backfilled
with an invented acquisition time. Retries read the same immutable handoff
and verify hosted publication on the same issue keys. Hopsworks readback
checks include raw and engineered features, forecast rows, an issue marker
and agent activity. Incomplete issues have an explicit operational record.
Local failure diagnostics identify the stage. Forecasts and activities
already verified in Hopsworks remain durable across runners.

The hosted writer verifies each exact upload using a download. Hopsworks
feature-group writes still require a live readback test on the intended
project. The scoped smoke reads one previously retained, verified capture
and its matching handoff when available. The manual registry task downloads a
previously authorized registry-candidates artifact by Actions run ID. Its
comparison and models directories must match the frozen generation checksums.
The existing registry-smoke interface bounds the upload and uses the
separate forecasting interpreter to probe reloaded predictions. Keep registry
versions and digest/parity evidence. Do not share raw checkpoint or LLM
activity files with the dashboard. Publish the sanitized, immutable
public.json through an approved read-only delivery path.

The Actions workflow describes hourly :12 UTC and daily 03:43 UTC execution.
Enable ATMOSIQ_ENABLE_OPERATIONAL only after the default branch release and
explicit authorization. Keep the old pilot schedule disabled when using this
workflow. The writer is serialized per Lahore environment and the workflow
caps each hosted run at 25 minutes. The store transfer cap is 16 MB per
checkpoint. The working ledger retains an eight-day forecast window and the
last healthy issue, while hosted rows remain individually queryable. Confirm
capture and activity growth, API quotas and storage retention before enabling
schedules. A late trigger is recorded as missed if recovery does not prove an
original capture.

## Training and promotion

Daily runs evaluate a digest-bound operational plan and cohort if supplied.
Drift runs read retained breach evidence and the corresponding request from
the same handoff. Near-term repeated requests are deduplicated by ID and
reference with a 24-hour cooldown. Insufficient compatible sources, mature
labels, paired baseline coverage or required history produce a recorded
skip. The plan declares fit, calibration, selection and comparison intervals.
Origins and targets stay within their partition and the fitting stages
cannot see comparison targets. Forecast evaluation retains per-output and
per-horizon paired scores, the +24 check, and an incumbent decision.

The orchestration supports SARIMAX, Random Forest and LSTM through the
operational adapter interface. The task does not yet bind production training
adapters or eligible datasets. The independently versioned operational
science work must qualify matching providers, targets and training adapters.
Fixture adapters verify the dispatch and evaluation contract only. Hosted
registry smoke is separate from operational candidate selection. No workflow
can promote a production model, and the retrospective evaluation is excluded
from this decision path.

## Verification and audit mapping

The local suite covers R05, R08, R13–R14, R17, R20, R22–R24, R35, R37, R38
and R40 with evidence of immutable replay, skipped ineligible training,
drift cooldown, phase-specific failure records and hosted-protocol test
doubles. Separate hosted evidence remains required for publication, scheduled
recovery and a live registry round trip. A06 remains partial pending durable
hosted recovery on an outage beyond the pilot artifact window. A07 gains
platform locks and retains clean-environment evidence separately from remote
CI status. T02 remains externally constrained pending owner-approved
Hopsworks readback. Scientific findings retain their existing status.
