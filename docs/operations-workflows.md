# Automated Lahore operations

## Controlled qualification on the default branch

The manual **Lahore qualification smoke** workflow runs a protected, one-slot
Feature Store smoke on `main`. It requires `confirmed=true`, the exact UTC hour of a verified
capture, and approval from the required reviewer in `atmosiq-operations`.
The environment allows the `main` branch and disables administrator bypass.
The project owner is the reviewer for this single-owner pilot. The qualification
workflow performs Feature Store verification only. Operational scheduling,
legacy collection, training and promotion stay disabled.

Set `ATMOSIQ_PIPELINE_DATASET` to `Resources/atmosiq-pilot` in
`atmosiq-operations`. Use `HOPSWORKS_SMOKE_API_KEY` in that environment for
project lookup, dataset read and Feature Store access. The smoke fixes the
target to `atmosiq_pilot` on `eu-west.cloud.hopsworks.ai` and uses the pinned
store environment. The original Hopsworks and Groq credentials are reserved
for their separately approved uses. The smoke reads one retained capture and
its matching handoff when present, then checks bounded Feature Store upserts
by exact readback. Seeding a private capture or checkpoint requires separate
authorization and access. Use the slot from the original verified capture.
Preserve its acquisition times, source metadata and checksums.

The smoke uses one runner with a 25-minute hard timeout. Allow up to 25
minutes for a separately approved recovery run. Pause at 20 minutes, on any
quota or rate-limit error, when the next run would exceed the approved budget,
or if a checkpoint reaches 12 MB compressed or 64 MB expanded. Treat a
missing or mismatched capture, unexpected target or write, or failed exact
readback as a stop condition. Stop dispatches, reject pending approvals and
cancel an affected run. Preserve verified objects and evidence. Restore only
from an approved immutable checkpoint in a fresh runner, and use a reviewed
disabling or revert PR for release rollback. Public deployment remains on hold.

The separate **Lahore capture readback** workflow verifies the existing 225
rows in `lahore_operational_captures` v1 for `2026-12-23T03:00:00Z`. It requires
the same protected review and an explicit dispatch confirmation. The verifier
checks the original capture digest, opens a fresh Feature Store connection,
and checks the exact issue both with the original smoke time bounds and across
the whole issue. It emits a sanitized receipt with matching counts and checksums.
This path performs read-only dataset and Feature Store calls. Stop at 20 minutes
if completion is unlikely. The runner stops at 25 minutes.

The manual **Lahore hourly feature qualification** workflow uses the same
approved capture and protected review to qualify one row in
`lahore_hourly_features` v1. It pins the capture and embedded feature digests
and uses the stored verified-track feature row. The group must have the
expected offline Delta schema. An existing row for the issue must match the
canonical projection exactly. An absent group requires `allow_create=true`
in addition to `confirmed=true` and the exact approved slot. The first upsert
must pass an exact full-issue readback on a fresh connection before the second
upsert can proceed. A second fresh readback checks that exactly one matching
row remains. The receipt reports the verified write and row counts. The
workflow leaves the existing capture rows intact. Apply the same 20-minute
intervention threshold and 25-minute hard timeout. Preserve any first write
after a failure and seek review before retrying.

The manual **Lahore prospective capture qualification** workflow prepares one
private capture at a time. The protected `ATMOSIQ_CAPTURE_PILOT_START` variable
identifies the first of two consecutive UTC hours. A dispatch needs `main`,
`confirmed=true`, one exact slot and environment approval. Inspect the slot
before calling providers. An existing verified bundle is read-only replay and
can be checked against a prior digest. An expired empty slot reports `missed`.
Only a current-hour slot can collect fresh data. Preserve the two original
provider response bodies, their digests and request and receipt timestamps.
Acquisition is evidence of availability by the receipt time. Provider
publication time remains unknown when the response supplies no such evidence.

The store steps require a dedicated `HOPSWORKS_CAPTURE_API_KEY` for
`atmosiq_pilot`, with project access, dataset read and dataset creation scopes.
The acquisition step receives no Hopsworks key. Store at most one object at
`Resources/atmosiq-pilot/<UTC slot>/capture.json`, with no overwrite and a
fresh-connection SHA-256 and restoration check. The receipt distinguishes
acquisition, validation, verified upload and verified reuse. An interrupted
upload is unresolved until a separate exact-slot read-only check. Preserve
existing evidence and stop on conflicting values, quota or schema errors.
Bound each original source body at 128 KiB and each bundle at 1 MiB. Use a
15-second provider socket timeout with at most three attempts per source.
Intervene at 20 minutes when completion is unlikely. The job stops at 25
minutes. This path accumulates source evidence independently of forecasting
and checkpoint recovery. The two prospective slots require separate execution
approval.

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
confirmation. Live wording uses the protected `OPENROUTER_API_KEY` and
`OPENROUTER_MODEL=nvidia/nemotron-3.5-lightning:free` settings. The protected
`openrouter-agents` operation compares two headlines against deterministic
alert and report facts, then verifies two call logs in the existing activity
group. The SDK worker keeps credentials out of public snapshots.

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

The isolated store worker reports the failing stage, exception class and any
available structured HTTP status or Hopsworks service code. A Feature Store
failure also identifies the group and version. A fresh connection can report
an inner authentication or store lookup failure. Query, response conversion,
canonical record mismatch and incomplete durable readback have distinct
stages. The worker suppresses unrestricted SDK output and exits on the first
failure. A failed readback can follow a committed upsert. Inspect the existing
rows before authorizing a repeat.

### Ledger recovery and retention

The recovery worker checks a checkpoint in a temporary file beside the working
ledger. It verifies SQLite integrity, schema, foreign keys, the UTC slot and the
forecast records before closing the checkpoint and replacing the ledger with a
single filesystem operation. A rejected checkpoint leaves the existing ledger
in place and stops recovery with a bounded diagnostic code. The serialized
writer uses standalone SQLite files. Recovery stops if the destination has a
rollback journal, WAL or shared-memory file. A terminated process can leave an
unused temporary sibling. Recovery never selects it as a checkpoint.

New checkpoints record their slot explicitly. A legacy SQLite checkpoint can
still be restored when its newest issue matches the requested slot and its
retained records pass validation. A legacy completed issue with every row
already pruned outside the retention window keeps its execution record and
reports its forecast data as unavailable. Recovery does not infer an archive
reference or historical health for those issues.

Local forecast availability is separate from the recorded execution outcome.

| Availability | Local meaning |
| --- | --- |
| Retained | A completed issue has all 192 verified forecast keys. Its forecast health can be healthy or degraded. |
| Archived | The forecast rows were pruned after a matching durable private handoff was verified. The ledger retains the historical execution health, handoff reference and SHA-256. |
| Incomplete | Execution has not completed successfully. The ledger preserves the recorded state and any available forecast rows. |
| Unavailable | A recorded completion has missing rows and has no verified local archive reference. Historical completion is still recorded. |

The eight-day window includes its lower boundary. Retention always preserves
the latest healthy issue and keeps rows when no matching durable handoff can
be verified. The archive reference and forecast deletion commit together in
the checkpoint copy. A retry can use a matching handoff with verified private
forecast rows, including after local pruning. A completion marker with missing
or invalid private rows yields an unavailable result. Closed SQLite pages can
be reused without reducing the uncompressed file size. Hosted storage growth
and recovery under the protected owner configuration still need verification.

Routine upserts write each applicable feature group once and verify the exact
keys and values from a fresh connection. Explicit smoke tests repeat the
upsert to probe idempotency. Replay preserves the publication identity. A
retry without verified completion rechecks the feature groups and reuses the
already verified public object if available. A completed replay is read-only.
The hosted writer verifies each exact file upload using a download. Hopsworks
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

### Hourly outcome

The workflow summary and `outcome.json` report execution, acquisition,
forecast health, freshness and publication separately. They include the slot,
phase, forecast key count, expected coverage of 192 keys and publication ID
when available. The status of an individual run can differ from the latest
verified dashboard snapshot.

| Dimension | States |
| --- | --- |
| Execution | Completed or failed. A run can successfully record a missed slot or publish a validated partial issue. |
| Acquisition | Verified, missed, incomplete or not verified when processing stops before the capture can be checked. |
| Forecast | Healthy, degraded (including provider fallback), or unavailable. Unavailable includes partial forecasts with usable data below the required coverage. |
| Freshness | Fresh or stale as of the run, based on the verified cutoff and the two-hour window. Older replay records without a recorded cutoff report unknown. |
| Publication | Verified after completion readback, failed during a publication attempt, incomplete when an existing completion cannot be independently verified, or not attempted. |

The ledger retains forecast health and records verified acquisition on new
forecast activity. The dashboard displays these from the validated snapshot
and identifies that snapshot's issue. Workflow diagnostics describe missed or
failed attempts separately. A failed attempt preserves the previous healthy
snapshot. Operational health alone does not establish scientific eligibility.

## Training and promotion

Daily runs evaluate a digest-bound operational plan and cohort if supplied.
Drift-triggered training dispatch requires a fresh healthy issue, verified
completion and public readback, and a recorded breach and matching request
from that issue's private handoff. Future, stale, degraded, mismatched and
unverified issues are ineligible for drift-triggered training. Drift detection
and diagnostic activity remain available. Repeated requests are deduplicated by ID and
reference with a 24-hour cooldown. Insufficient compatible sources, mature
labels, paired baseline coverage or required history produce a recorded
skip. The plan declares fit, calibration, selection and comparison intervals.
Origins and targets stay within their partition and the fitting stages
cannot see comparison targets. Forecast evaluation retains per-output and
per-horizon paired scores, the +24 check, and an incumbent decision.

The operational cohort key is the UTC forecast origin, output and horizon.
The origin must fall on a UTC hour and the valid time must equal the origin
plus the horizon. The workflow rejects naive or invalid timestamps and
duplicate keys, including equivalent offset spellings and conflicting
records, before they can count toward coverage. Invalid cohorts reach no
training adapter. Distinct origins and horizons can share a valid time.
Candidate and incumbent comparisons use the same canonical forecast keys.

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

The offline checkpoint sizing fixture simulated 744 hourly issues, with 192
forecast rows per issue. After retention the last sample kept 37,440 local
forecast rows and 549 verified archive references. It restored all 192 latest
healthy keys and retained the original database after rejecting a corrupt
checkpoint. Its final checkpoint was 69.36 MB raw and 2.61 MB compressed.
Offline compaction reduced the copy to 30.83 MB raw and 1.05 MB compressed.
The hourly workflow keeps the existing checkpoint path. Use the measurements
to size a bounded pilot and verify sustained growth, account limits and
cross-runner recovery with the owner before enabling schedules.

## Hourly feature qualification diagnostics

Hopsworks 5.2.1's Pandas validator can compare `pd.NA` as a Boolean when
a nullable text column consists entirely of nulls. The pinned 230-column
hourly row has eight such text columns. The wire frame uses nullable text
with a NaN missing-value representation so SDK length validation works
while Arrow preserves the string types and nulls. Canonical row values,
primary keys, timestamp checks and fresh two-upsert readback are preserved.
Verify the correction through the protected one-slot hourly qualification
before declaring hosted persistence complete.

After release and execution approval, the manual **Inspect hosted hourly
feature** workflow runs on `main` in `atmosiq-operations`. It requires
`confirmed=true`, an owner-reviewed deployment and the existing smoke
credential. Its job has a 10-minute maximum. It pins
`inspect-hourly-feature 2026-12-23T03:00:00Z` and the approved
`Resources/atmosiq-pilot` dataset. The command verifies the original capture and
feature bytes before making the exact 230-column projection. It reads metadata
for `lahore_hourly_features` v1 and, when present, validates the same-slot
rows. An absent group or zero matching rows are observations. This command
performs no hosted writes.

An `hourly_row_validation` failure identifies the projection or frame.
`hourly_metadata_validation` identifies hosted metadata, with admission and
readback named for a schema mismatch. Readback query, response normalization,
canonical verification and durable completeness retain their own diagnostics.
The hourly CLI closes the SDK connection while logging is suppressed and
preserves the primary failure if cleanup also fails. Reports expose exception
classes and structured service codes. They exclude provider text and credentials.

The earlier hosted `schema_validation / TypeError` remains unresolved. Local
projection and a later absent-group inspection do not identify its original
operand. A hosted write qualification requires separate authorization.

## Protected research evidence qualification

The manual research workflow accepts the approved main SHA and one fixed operation.
It requires owner approval in `atmosiq-operations` and shares the operational
concurrency group. A failed run requires separate review before another dispatch.

The Registry steps use the project Model Registry credential. They accept only the
pinned SARIMAX v1 research package and verify the recorded training dates, validation
metrics and fixture inference. The registration is tagged research-only in its
description and does not change routing or champion status. Recovery reads the one
pinned isolated checkpoint with the restricted smoke credential and restores it in
runner scratch. It verifies the expected degraded 192-key issue and four activities.

Wording preparation retrieves the pinned capture with the restricted smoke credential,
then builds and hashes the packet in the locked forecasting runtime. Only the wording
step receives the Groq key. There are at most two calls, each with a five-second
deadline and 256 completion tokens. The full prompt evidence stays in runner scratch.
The public job log records the prompt SHA-256, accepted response indices, fact count,
latency and status.
## Bounded unattended capture pilot

`capture-pilot.yml` is a capture-only scheduler. The repository enable switch
defaults to off. Once separately activated, it uses the `atmosiq-capture-pilot`
environment with main-only deployment and the restricted
`HOPSWORKS_CAPTURE_API_KEY`. Configure this environment without per-hour review.
The existing `atmosiq-operations` reviewer policy applies to the other workflows.

Set repository variables `ATMOSIQ_CAPTURE_PILOT_BEGIN` and
`ATMOSIQ_CAPTURE_PILOT_END` to canonical UTC hours (`YYYY-MM-DDTHH:00:00Z`),
with an exclusive end no more than 168 hours after start. Set
`ATMOSIQ_CAPTURE_PILOT_RELEASE` to the reviewed commit SHA and enable
`ATMOSIQ_CAPTURE_PILOT_ENABLED=true` only after activation approval. The checkout
is pinned to that commit. Admission verifies the actual default-branch scheduler
matches the reviewed workflow, so an unrelated default-branch merge can proceed
without automatically changing the capture worker. Set
`ATMOSIQ_CAPTURE_REVIEWED_START` to this pilot's exact start after the 48-hour
evidence review. The pilot pauses acquisitions at 48 hours until then.

The UTC `:11` trigger uses the UTC hour of the recorded GitHub run creation.
Admission accepts a delayed first attempt when the run was created at or after
`:11` and the full ten-minute reservation still fits before `:55` of that hour.
Admission therefore closes at `:45`. Each capture phase still requires the
admitted hour and stops at `:55`. The stored issue cutoff and receipt times
come from actual acquisition. Serial execution and the immutable path prevent
duplicate writes. The runner reads a bounded GitHub Actions history before
accessing capture credentials. Prior failed, cancelled or timed-out runs stop
subsequent acquisitions in the same pilot window. Admission accounts for the
original attempt when a skipped rerun has replaced its GitHub rollup.
A missing or inconsistent
history also stops admission. GitHub can drop or delay scheduled triggers.
Record absent hours as gaps and preserve their actual availability status.

Each capture is limited to 128 KiB, one immutable upload and one fresh SHA-256
readback. An existing verified object is read without an upload or provider
request. The maximum for 168 slots is 21 MiB retained, 42 MiB of bundle transfer
and 1,008 provider requests including bounded transient retries. Service overhead
is additional. The admission and capture jobs together allow ten minutes per
slot. Admission reserves the full ten minutes against the 420-minute total,
using prior elapsed workflow time as the conservative accounting measure.

At 48 hours review verified slot coverage, bundle and runner usage, any provider
or store error, and source completeness. Clear `ATMOSIQ_CAPTURE_PILOT_ENABLED`
or disable the workflow to stop new attempts. Cancel any in-flight job if an
immediate stop is needed. After expiry, the lightweight admission check exits
without reaching the capture job. Preserve the stored evidence during rollback.
Training, model registration, forecast publication and GenAI are outside this
workflow's credential and execution scope.
