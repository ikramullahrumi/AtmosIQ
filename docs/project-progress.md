# AtmosIQ implementation status

The runnable implementation and Python CI are on [develop](https://github.com/ikramullahrumi/AtmosIQ/tree/develop). The default branch [main](https://github.com/ikramullahrumi/AtmosIQ/tree/main) contains the repository landing files and remains the release branch. There is no public deployment. The collection workflow on `develop` has a manual pilot path and a guarded hourly schedule. Production scheduling is disabled.

## Implemented on develop

| Area | Evidence | Remaining scope |
| --- | --- | --- |
| Historical acquisition and EDA | 17,520 aligned UTC hours from 315 checkpoints, seasonal and full-period analysis, and stable acquisition identities. [Historical assessment](lahore-full-history.md) · [Archive provenance PR](https://github.com/ikramullahrumi/AtmosIQ/pull/19) | Historical publication timing and independent target validation. |
| Operational data and features | GFS and CAMS capture pilot, point-in-time feature generation, and local schema and recovery coverage. [Forecasting data](forecasting-data.md) · [Pilot recovery PR](https://github.com/ikramullahrumi/AtmosIQ/pull/23) | Hosted Feature Store behavior, durable recovery, and production scheduling. |
| Forecasting research | Climatology, persistence, SARIMAX, Random Forest, and LSTM cover eight outputs and 24 horizons in retrospective validation. [Baselines](baseline-forecasting.md) · [SARIMAX](sarimax-forecasting.md) · [Random Forest](random-forest-forecasting.md) | Independent observed outcomes, final-test evaluation, and model promotion. |
| Benchmark publication | Local immutable generations with artifact verification, legacy adoption, and reload parity. [Artifact guide](benchmark-artifacts.md) · [Publication PR](https://github.com/ikramullahrumi/AtmosIQ/pull/21) | Hosted model registration and promotion. |
| Continuous integration | Ruff and 119 tests passed on the reviewed architecture and recovery change. [Python CI](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/48852523977) | The Actions runtime deprecation warning remains deferred. |

## Scientific evaluation

The scientific v2 comparison has verified baseline, SARIMAX, Random Forest, and LSTM generations. The Random Forest retry completed after the candidate-mask correction in [PR #29](https://github.com/ikramullahrumi/AtmosIQ/pull/29). The [LSTM milestone](lstm-forecasting.md) completed its full-archive benchmark. The [model selection and explanation work](model-selection.md) reproduces the five-model comparison and records provisional recommendations. Verified-model TreeSHAP passed on all 36 samples. The LSTM attribution checks withheld all 36 attempted explanations. [Evaluation protocol](evaluation-protocol.md) | [LSTM issue #30](https://github.com/ikramullahrumi/AtmosIQ/issues/30)

## Remaining deliverables

- The one-time [final retrospective evaluation](final-retrospective.md) is complete. The frozen routing remains a candidate portfolio. The [operational interface and storage milestone](operational-infrastructure.md) has local fixtures and awaits hosted access.
- Verify hosted Feature Store and Model Registry behavior. Connect inference, training, and model promotion to evidence from scheduled and drift-triggered workflows.
- The [four LangGraph agents](agents.md) are integrated in develop with ledger checkpoints. Hosted activity storage and prospective monitoring remain pending. The [automation workflow](operations-workflows.md) records local recovery evidence and the remaining hosted and operational qualification steps.
- Deploy the public dashboard and demonstrate the full hosted workflow. The [requirements](requirements.md) record the assignment deliverables, source distinctions, and submission deadline.
