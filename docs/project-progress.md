# AtmosIQ implementation status

Reviewed qualification releases are on [main](https://github.com/ikramullahrumi/AtmosIQ/tree/main). The [public dashboard](https://atmosiq-shine.streamlit.app/) supports signed-out demonstration access and an explicit unavailable-live state. The [technical report](final-technical-report.md) and [issue #38](https://github.com/ikramullahrumi/AtmosIQ/issues/38) track hosted acceptance.

## Implementation and qualification

| Area | Evidence | Remaining scope |
| --- | --- | --- |
| Historical acquisition and EDA | 17,520 aligned UTC hours from 315 checkpoints, seasonal and full-period analysis, and stable acquisition identities. [Historical assessment](lahore-full-history.md) · [Archive provenance PR](https://github.com/ikramullahrumi/AtmosIQ/pull/19) | Historical publication timing and independent target validation. |
| Operational data and features | Two protected prospective captures and immutable replay passed. Hopsworks verified the pinned capture and the 230-column engineered feature. The first scheduled admission skipped acquisition after GitHub created the run outside the authorized window. [Hosted hourly run](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52585990224) · [Scheduled run](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52647186322) | Successful scheduled acquisition and recurring engineered feature production. |
| Forecasting research | Climatology, persistence, SARIMAX, Random Forest, and LSTM cover eight outputs and 24 horizons in retrospective validation. [Baselines](baseline-forecasting.md) · [SARIMAX](sarimax-forecasting.md) · [Random Forest](random-forest-forecasting.md) | Independent observed outcomes, final-test evaluation, and model promotion. |
| Benchmark and Registry artifacts | Independent Hopsworks retrieval and checksum verification exercised the existing research-only SARIMAX package through the Forecast Agent. [Registry run](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52587945408) | Compatible operational model binding, prospective comparison and champion qualification. |
| Continuous integration | The cutoff-precision fix passed all four native jobs before and after merge. [PR #67](https://github.com/ikramullahrumi/AtmosIQ/pull/67) · [Post-merge CI](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52597306685) | Track ongoing hosted verification separately from CI. |

## Scientific evaluation

The scientific v2 comparison has verified baseline, SARIMAX, Random Forest, and LSTM generations. The Random Forest retry completed after the candidate-mask correction in [PR #29](https://github.com/ikramullahrumi/AtmosIQ/pull/29). The [LSTM milestone](lstm-forecasting.md) completed its full-archive benchmark. The [model selection and explanation work](model-selection.md) reproduces the five-model comparison and records provisional recommendations. Verified-model TreeSHAP passed on all 36 samples. The LSTM attribution checks withheld all 36 attempted explanations. [Evaluation protocol](evaluation-protocol.md) | [LSTM issue #30](https://github.com/ikramullahrumi/AtmosIQ/issues/30)

## Remaining deliverables

- Preserve the [retrospective evaluation](final-retrospective.md) and frozen routing while obtaining mature, common-key comparisons for source-compatible operational models.
- Continue the bounded capture pilot with the January 1 review before hour 49. Qualify recurring feature persistence, hosted inference, and eligible scheduled and drift-triggered training as separate steps.
- Verify current hosted agent activity, prospective monitoring and live wording. The [four LangGraph agents](agents.md) share a ledger, and a new runner verified isolated checkpoint recovery. [Recovery run](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52529002797)
- Verify one current durable publication on the existing public dashboard. The [requirements](requirements.md) record all assignment acceptance criteria.
