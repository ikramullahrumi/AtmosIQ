# Public snapshot contract

Automation publishes a read-only JSON envelope with schema version 1 and a
SHA-256 digest of the canonical `content` object. The content includes an
explicit source mode, UTC generation time, and a bounded list of current
conditions, forecast rows and public agent activity. An issue belongs to
Lahore and carries a UTC forecast hour, acquisition cutoff, portfolio
identity, publication state and health.

Forecast keys are unique per issue and comprise the output and horizon
(+1 through +24). Each row carries an independently checked valid time,
unit, value or unavailable status, source, model, version and fallback
reason. The renderer may expose partial issues without filling gaps.
Completed issues have all 192 keys. Degraded issues retain their status.
The hosted export remains distinct from intentionally generated demo data.

Current records include output, value, unit, valid time, acquisition time,
provider and record type. Weather and AQI sources keep their actual provider
classification. Activities carry a stable event ID, run ID, UTC issue and
recording times, and an allowlisted public payload. Secret-bearing credentials,
provider transport logs, raw prompts, and private evidence have no public
representation. Daily reports, alerts, drift events and summary LLM outcomes
retain links to their recorded issue.

The dashboard validates the envelope before serving it. A local file or bounded,
read-only HTTPS endpoint may supply it. Retrieval failure stays visible. Demo
mode is explicitly selected and never appears as a live fallback. Historical
research is loaded separately through a digest-bound export with cohort,
generation and scale metadata.
