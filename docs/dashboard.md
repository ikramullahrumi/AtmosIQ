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

The dashboard uses short live cache intervals and digest-verified, cached
research. It handles stale, unavailable and incomplete data independently.
Readers can inspect actual values and provenance in a table without
relying on color. Browser screenshots and runtime measurement belong under
ignored artifacts rather than source control.

To repeat the visual smoke, install Playwright in a development environment
and run tests/browser_review.py with a loopback app URL and an ignored output
directory. The script checks all five pages and a narrow viewport. It needs
the verified local research export. Production acceptance still requires
a signed-out Streamlit deployment, authorized hosted readback, and checks on
real published issues. The dashboard advances R17–R19, R25–R26, R28–R31 and
R44 locally. It does not close the hosted release finding D05.
