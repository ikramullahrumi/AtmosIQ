# AtmosIQ intelligence dashboard

Run from the dashboard worktree in a clean Python 3.13 environment:

```powershell
python -m pip install -e '.[dashboard]'
python -m streamlit run dashboard.py
```

The overview shows Lahore local time and current provider values, with source
and issue freshness visible. Forecast intelligence uses one issue across eight
outputs and 24 hours, with explicit gaps and a compass plot for direction.
Alerts and reports retain recorded sources, thresholds, guidance and issue
references. Historical analysis includes seasonal and hourly profiles,
missingness, distributions, relationships and extrema. The comparison view
shows paired per-output metrics and +24 results, rain reliability, wet/dry
scores and circular wind handling. Agent activity separates workflow outcomes,
LLM failures and drift requests from scientific evidence readiness.

Set ATMOSIQ_SNAPSHOT to an approved local snapshot or HTTPS read endpoint.
Start in Live mode. Select Demonstration explicitly to inspect synthetic
current conditions, degraded forecasts and agent states. A shareable demo
URL can include ?data=demo. Unavailable live access stays unavailable. The
app does not load an SDK or invoke models, provider calls or hosted writes
on page requests. Only the lightweight public metadata is ingested.

## Connecting a verified live feed

After the private hourly pipeline has a completed issue, retrieve its
`handoff.json`, `complete.json` and `public.json` from durable storage using a
reviewed read-only account. Export the exact public envelope locally:

```powershell
python -m atmosiq.dashboard_feed --slot $slot --handoff handoff.json `
  --completion complete.json --public-readback public.json --output current.json
```

When updating an existing public feed, also pass the current served file as
`--previous-public`. The exporter rejects older issues, conflicting bytes for
the same issue, missing publication confirmation and any disagreement between
private and public projections. The original issue time, freshness, source
provenance and forecast method labels are preserved. Only `current.json` is
intended for an approved public endpoint. The private handoff and completion
marker stay in protected storage.

For the existing Community Cloud application, set `ATMOSIQ_SNAPSHOT` to the
reviewed HTTPS URL for `current.json` and verify byte-level readback and
signed-out Live mode on the existing app URL. This uses no application-level
Hopsworks credential. Keep the unavailable state until the first real completed
publication has passed readback and is approved for public distribution.

Set ATMOSIQ_RESEARCH to a verified research export. To build one from the
existing artifacts:

```powershell
python -m atmosiq.dashboard_research --evidence C:/AtmosIQ/artifacts --output research.json
```

The exporter checks the historical archive, comparison and held-out
identities and the verified TreeSHAP output. Local and global explanations
are tied to their model and output scale. The LSTM view discloses withheld
attribution. Treat historical sources as modeled/reanalysis evidence and
retain the rain event convention. Public distribution of a generated export
requires approval of the underlying artifact sharing rights.

Local snapshot files are read on each live render. HTTPS reads share a
process-local cache by configured endpoint. Set `ATMOSIQ_SNAPSHOT_CACHE_SECONDS`
to an integer from 1 to 300 seconds (default 30). **Refresh live data** requests
revalidation, coalesces with an in-flight request and has a one-second
cooldown. Ordinary renders use the current result for the configured lifetime,
including after a failure. A hosted endpoint must honor revalidation.

Each HTTPS attempt has a six-second total deadline, a three-second socket
inactivity timeout, up to two HTTPS redirects, a 2,000,000-byte body limit
and zero retries. The app terminates the reader process on deadline. It
shows sanitized connection status and timestamps separately from the issue
and publication times. Valid complete data may remain visible as cached
after a failed or partial refresh. Research exports are cached separately
by file and modification time.
Readers can inspect actual values and provenance in a table without
relying on color. Browser screenshots and runtime measurement belong under
ignored artifacts rather than source control.

CI installs the matching CPython 3.13 forecast and dashboard locks in one
hash-checked transaction. The dashboard locks resolve the `dashboard` extra
against the existing forecast pins. Regenerate each dashboard lock with the
command in its header after a dependency change, then verify both locks
together. Operational workers continue to use the forecast and store locks.

To repeat the visual smoke, install Playwright in a development environment
and run tests/browser_review.py with a loopback app URL and an ignored output
directory. The script checks all five pages and a narrow viewport. It needs
the verified local research export. Production acceptance still requires
a signed-out Streamlit deployment, authorized hosted readback, and checks on
real published issues. The dashboard advances R17–R19, R25–R26, R28–R31 and
R44 locally. It does not close the hosted release finding D05.
