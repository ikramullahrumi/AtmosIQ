# AtmosIQ agents

The four-node LangGraph workflow runs Forecast after a complete, eligible Lahore
capture, then Alert and Drift. Reporting runs for a due daily report or a new
alert transition. All nodes use one issue and acquisition cutoff. Forecast rows
stay in the existing ledger and include the exact route, provenance and status.
Alert and Reporting read those rows. A completed provider-backed issue remains
degraded and leaves the latest healthy issue reference intact. Missing rows and
staleness remain explicit in agent decisions and reports.

## Run locally

Install the `agents` extra in the pinned forecasting environment. Run this
command after the collector publishes the issue. Set `$cutoffUtc` to that
capture's recorded issue timestamp within `$issueUtc`. Enable fallback only for
the desired outputs using repeated `--provider-fallback` options.

```powershell
.venv/Scripts/python.exe -m pip install '.[agents]'
.venv/Scripts/python.exe -m atmosiq.agents --issue $issueUtc --cutoff $cutoffUtc `
  --portfolio-version $portfolio --captures artifacts/lahore-live `
  --packages artifacts/operational-infrastructure/models
```

The CLI also accepts a versioned `--input-file` export and an explicit `--as-of`
for replay. The forecast node gates execution on verified origin and +1 to +24
capture coverage for both sources. At more than two hours after the capture
cutoff, alert evaluation returns insufficient evidence. Reports retain the
stale label and forecast valid times. Pass `--daily` when the daily report is
due, before that issue's first run. The daily key is the Lahore calendar date.
Alert reports are keyed by alert transition. The report includes forecast
extrema, peak valid hours, source counts, health and available monitoring results.

## Alert thresholds

All crossings are inclusive. The values below are rule boundaries and the
ordered numbers define increasing decision severity within each rule. The
ruleset content determines the policy version. Custom policies use `--rules`
with an object containing `schema_version: 1` and a `rules` array. Each entry
has `name`, `category`, `output`, `levels`, `source` and optional `lower`.

| Rule | Boundaries | Basis |
| --- | --- | --- |
| US AQI | ≥101, ≥151, ≥201 | U.S. EPA category boundaries applied to forecast US AQI. The source value remains modeled and the app severity is a local decision level. [AirNow AQI scale](https://www.airnow.gov/aqi/aqi-basics/) |
| High and low temperature | ≥38, ≥42 °C or ≤5, ≤0 °C | Project planning advisories for unusually hot or cold forecast hours. Temperature alone does not represent combined heat stress. |
| Precipitation amount | ≥5, ≥15 mm in the preceding hour | Project planning advisories for wetter forecast hours. |
| Rain probability | ≥0.70, ≥0.90 | Project planning advisories for a high chance of rain. Provider probability retains its separate event semantics and provider provenance. |
| Relative humidity | ≥85, ≥95% | Project planning advisories for high humidity. These thresholds carry no standalone health classification. |
| UV | ≥3, ≥8 | WHO sun-protection bands. [WHO UV Index guidance](https://www.who.int/news-room/questions-and-answers/item/radiation-the-ultraviolet-%28uv%29-index) |
| Wind | ≥35, ≥55 km/h at 10 m | Project planning advisories for stronger sustained wind. Direction gives context when available. Direction alone does not trigger a hazard. |

Temperature, precipitation, humidity and wind defaults are configurable project
thresholds for planning. They do not represent official local warnings. Open the
advisory on a crossing, escalate on a higher level, and resolve when all 24
hours support a clear decision. Subsequent issues with incomplete evidence leave
the last known episode state intact. Advice is recorded separately for the
general public, sensitive groups and outdoor workers.

## Monitoring inputs

Pass `--monitoring` an object with `schema_version: 1`, `references`, and
`samples`. The reference producer should pin an identity to each compatible
training distribution or validation-error cohort. A reference includes `name`,
`kind` (`data` or `performance`), `metric`, `source`, `definition`, `unit`,
`reference`, `values`, `threshold`, and optional `minimum` (default 24). A
performance reference also supplies `model_version` and `horizon`.

Each sample supplies `kind`, `metric`, `source`, `definition`, `unit`,
`valid_time`, `acquired_at` and `value` from an evidenced capture or realized
target. Time fields are UTC. Collection time must be at or before the evaluation
cutoff, and data older than the trailing seven-day window are excluded. One
unambiguous sample per hour is eligible. Source, definition and unit must match.
Performance joins persisted non-fallback forecasts by model version, horizon
and valid time. A rain target is binary. Unmatched and conflicting observations
do not count toward the minimum.

Data drift uses the two-sample empirical KS distance as a descriptive effect
size. Performance drift uses current mean error minus the mean validation
error. The error is absolute for scalar outputs, circular absolute for direction,
and squared probability error for rain. Both cohorts need at least the configured
minimum. A score at or above threshold records a breach. Reference producers
must pick thresholds in the metric's units and supply a compatible cohort.
Serial dependence and overlapping horizons limit statistical interpretation.
Incompatible sources and insufficient sample counts yield an explicit evidence
status. Notification and retraining requests are local and deduplicated by
monitor, reference and Lahore date.

## Wording and records

Both Alert and Reporting default to deterministic text. With separately
authorized live access, inject `GROQ_API_KEY` and `GROQ_MODEL` as execution
settings and pass `--owner-confirmed-llm`. The provider selects from approved
headlines using a validated JSON response. Numerical facts, severity, thresholds
and audience guidance are rendered deterministically. Per-attempt timeouts and
bounded retries fall back to the default on failures. Logged prompts contain only
fixed templates. Call logs retain the validated response or a failure code,
along with agent identity, attempt and latency. Transport headers and raw invalid
responses stay out of persistent state. [Groq JSON output guide](https://console.groq.com/docs/structured-outputs)

Every activity has a stable `event_id`, `run_id`, `kind`, location, UTC issue
time, UTC recording time and versioned payload. Agent payloads record node
outcome and references. Alert payloads retain the episode ID, transition, rule,
source, triggers, guidance and limitations. Report payloads retain the trigger,
issue and alert references, coverage, provenance and text. LLM and drift records
retain their individual results. Request records refer to a drift event and carry
`pending_review`. Existing ledger checkpoints allow a fresh process to resume
without duplicate committed records. An interrupted in-flight provider call can
be retried if its outcome was never stored.

Local acceptance covers R15–R22, R29 and recovery under R40. Hosted log
persistence (R23), dispatch and scheduling (R24), eligible prospective monitoring
references, hosted registry connectivity and dashboard consumption remain pending.
Keep the forecasting and Hopsworks environments separated. Collect compatible
prospective input history before qualifying operational models. The initial
persistence routes need verified history through 23 hours before the issue.
