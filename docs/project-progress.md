# AtmosIQ implementation status

The runnable implementation and Python CI are on [develop](https://github.com/ikramullahrumi/AtmosIQ/tree/develop). The default branch [main](https://github.com/ikramullahrumi/AtmosIQ/tree/main) contains the repository landing files and remains the release branch. There is no public deployment. The collection workflow on `develop` has a manual pilot path and a guarded hourly schedule. Production scheduling is disabled.

## Implemented on develop

| Area | Evidence | Remaining scope |
| --- | --- | --- |
| Historical acquisition and EDA | 17,520 aligned UTC hours from 315 checkpoints, seasonal and full-period analysis, and stable acquisition identities. [Historical assessment](lahore-full-history.md) · [Archive provenance PR](https://github.com/ikramullahrumi/AtmosIQ/pull/19) | Historical publication timing and independent target validation. |
| Operational data and features | GFS and CAMS capture pilot, point-in-time feature generation, and local schema and recovery coverage. [Forecasting data](forecasting-data.md) · [Pilot recovery PR](https://github.com/ikramullahrumi/AtmosIQ/pull/23) | Hosted Feature Store behavior, durable recovery, and production scheduling. |
| Forecasting research | Climatology, persistence, SARIMAX, and Random Forest cover eight outputs and 24 horizons in retrospective validation. [Baselines](baseline-forecasting.md) · [SARIMAX](sarimax-forecasting.md) · [Random Forest](random-forest-forecasting.md) | Independent observed outcomes, final-test evaluation, LSTM, and model promotion. |
| Benchmark publication | Local immutable generations with artifact verification, legacy adoption, and reload parity. [Artifact guide](benchmark-artifacts.md) · [Publication PR](https://github.com/ikramullahrumi/AtmosIQ/pull/21) | Hosted model registration and promotion. |
| Continuous integration | Ruff and 119 tests passed on the reviewed architecture and recovery change. [Python CI](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/48852523977) | The Actions runtime deprecation warning remains deferred. |

## In review

Issue [#26](https://github.com/ikramullahrumi/AtmosIQ/issues/26) tracks the [scientific evaluation protocol](evaluation-protocol.md). The implementation uses separate fitting, calibration, selection, and internal comparison windows. New full-archive benchmarks and final-test evaluation remain pending. Documentation and reproducibility improvements are integrated through [PR #25](https://github.com/ikramullahrumi/AtmosIQ/pull/25).

## Remaining deliverables

- Complete the scientific protocol review and the benchmark experiments, then complete the three-family comparison, including LSTM and model explanations. Preserve final-test isolation until the protocol calls for evaluation.
- Verify hosted Feature Store and Model Registry behavior. Connect inference, training, and model promotion to evidence from scheduled and drift-triggered workflows.
- Implement the LangGraph forecast, alert, report, and drift nodes with persistent state and logs.
- Deploy the public dashboard and demonstrate the full hosted workflow. The [requirements](requirements.md) record the assignment deliverables, source distinctions, and submission deadline.
