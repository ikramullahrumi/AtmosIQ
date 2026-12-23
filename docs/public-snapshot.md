# Public snapshot contract

Automation publishes a read-only JSON envelope with schema version 2 and a
SHA-256 digest of the canonical `content` object. The content includes an
explicit source mode, UTC generation time, and a bounded list of current
conditions, forecast rows and public agent activity. The generation timestamp
is assigned during preparation and includes the latest selected activity.
It stays fixed on replay and is distinct from a dashboard retrieval. An issue belongs to
Lahore and carries a UTC forecast hour, acquisition cutoff, portfolio
identity, publication state and health.

Forecast keys are unique per issue and comprise the output and horizon
(+1 through +24). Each row repeats its issue time and carries a method
(`trained_model`, `persistence`, `provider_fallback` or demo
`illustration`), valid time, unit, value or unavailable status, model
identity and version, provenance references and fallback reason. The method
must agree with the recorded model and the fallback reason. A numeric or
explicitly undefined forecast requires nonempty provenance. Known provider
references contain a provider, availability time no later than the cutoff
and a digest. Other opaque identifiers link to model or input evidence.
Version 2 live issues and routed models require their pinned generation
digests. Provider versions use provider identifiers.
The renderer may expose partial issues without filling gaps.
Completed issues have all 192 keys. Degraded issues retain their status.
The hosted export remains distinct from intentionally generated demo data.

Numeric forecasts and current conditions must satisfy their declared units
and physical bounds. Rain probability is between zero and one. Humidity is
between zero and 100 percent. Precipitation, wind speed, UV index and AQI are
nonnegative. Wind direction uses degrees in the interval [0, 360). Values
must be finite. The contract rejects invalid values and preserves explicit
unavailable and calm-wind statuses.

Current records include output, value, unit, valid time, acquisition and
availability times, provider and record type. There is at most one row per
output. Valid time equals the displayed issue hour, and acquisition precedes
or equals availability, which is at or before the issue cutoff. GFS live
weather remains a provider forecast, CAMS live AQI remains a modeled estimate
and genuine observations retain their separate classification. Observation
acquisition cannot precede valid time. Availability is the local eligibility
time for the captured data.

Activities carry a stable event ID, run ID, UTC issue and recording times,
and an allowlisted public payload. Events may refer to earlier issues. They
must belong to the same location, belong to one issue per run, and satisfy
`activity issue <= recorded_at <= generated_at`. An activity issue cannot
be later than the displayed issue. Secret-bearing credentials,
provider transport logs, raw prompts, and private evidence have no public
representation. Daily reports, alerts, drift events and summary LLM outcomes
retain links to their recorded issue.
Each activity kind requires its identifying and status fields. Alerts require
an identity, title, recognized category, transition, severity, unit,
threshold evidence and guidance. Alert trigger times must lie within the
24-hour forecast window of the alert's own issue.

Version 1 remains readable. It omitted explicit per-row issue and method
fields and separate current availability. Readers verify its horizon
against the issue, derive its method from model provenance and use its
acquisition time as the current availability bound. Its generation timestamp
described the workflow's input cutoff and could precede events recorded during
that run. The dashboard rejects publication and activity recording timestamps
beyond its current clock plus five minutes. Version 2 also enforces the
internal publication-time bound without a skew allowance.

The dashboard validates the envelope before serving it. A local file or bounded,
read-only HTTPS endpoint may supply it. The configured endpoint remains the
source of trust, and the checksum detects corruption. A failed refresh does not replace a
previously validated complete issue. A valid partial publication can be
shown on a cold read or identified separately from the retained complete
issue. Retrieval failures and cached data stay visible. Demo
mode is explicitly selected and never appears as a live fallback. Historical
research is loaded separately through a digest-bound export with cohort,
generation and scale metadata.

## Private handoff and replay

The publisher projects the public forecast rows from one verified set of
private forecast records. It validates both representations against the
same issue, cutoff, portfolio, keys, values, units, model and provenance
before writing publication records. A version 2 private handoff carries the
SHA-256 of its canonical content, including the public envelope, as a
publication ID. The completion record carries the same ID. Legacy handoffs
still require matching private and public forecasts under their original
envelope version.

Raw capture persistence records the original input times independently of
forecast publication. The issue path validates the handoff before uploading
verified feature rows, the ledger checkpoint or the handoff. Publication
then writes and verifies the hosted forecast and activity records and
writes the public snapshot. The hosted issue markers require a verified
readback of that snapshot. The completion object is written last. Each durable
object has a fixed slot key. A retry checks the existing objects and reuses
the same handoff and IDs. A failure after writes begin can leave verified
records awaiting replay, while the last healthy publication remains
available at its original key. The storage backend does not provide a
transaction across those writes.
