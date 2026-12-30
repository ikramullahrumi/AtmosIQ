# AtmosIQ requirements

## Project scope

AtmosIQ is the Lahore implementation of AgentWeather for the 10Pearls SHINE Cohort 10 internship. The assignment calls for forecasts in six weather and air-quality categories, hazard alerts, a daily weather report, and forecast monitoring. See the [implementation status](project-progress.md) for current capabilities.

| Status | ID | Requirement | Acceptance criteria |
|---|---|---|---|
| [ ] | R32 | Run collection, training, inference, and reporting on a fully managed serverless stack. Use Python, scikit-learn, TensorFlow or PyTorch, SARIMAX or Prophet, Hopsworks Feature Store and Model Registry, LangGraph, an LLM API, GitHub Actions, Streamlit or Gradio, SHAP or LIME, and Git. Free data providers are specified in R01. | A hosted run links an ingestion timestamp and model version to a forecast visible on the public dashboard without a local process. Dependencies, deployed services, and provider choices are documented. |

## Study area

| Property | Specification |
|---|---|
| Location | Lahore, Punjab, Pakistan |
| Timezone | Asia/Karachi for display; UTC for storage and joins |
| Temporal resolution | Hourly |
| Forecast horizon | Hours +1 through +24 from one issue time |

## Data requirements

The brief names OpenWeather and AQICN. The mentor clarifications permit free substitutes and exclude the paid OpenWeather One Call API 3.0 (sources 4–5). Provider selection depends on Lahore coverage and permitted use. The historical backfill uses Open-Meteo products. Station validation remains limited.

| Status | ID | Requirement | Acceptance criteria |
|---|---|---|---|
| [ ] | R01 | Use free Lahore weather and air-quality data. Retain free OpenWeather forecast fields where suitable and AQICN where available. Use Open-Meteo or another permitted free source for UV in both historical and hourly ingestion. Open-Meteo can supply model-derived air quality; OpenAQ can supply station measurements where available. | A provider inventory maps every output to a usable source and sample record. It identifies both UV feeds, explains substitutions, and confirms no calls to OpenWeather One Call API 3.0. |
| [ ] | R43 | Historical coverage: mentor guidance suggests about six months as a minimum and one to two years as the target. The project target is two years of hourly data, subject to availability and usage rights. | For each output, a coverage table gives first and last timestamps, expected and usable hours, gaps, and the reason and modelling impact of any shortfall. |
| [ ] | R44 | Preserve source provenance for historical and live values. Distinguish measured observations, model-derived estimates, and provider forecasts. | Each field maps to its provider, station or grid location, units, record type, time basis, attribution, and usage terms. AQI records identify their scale; forecast inputs retain issue and valid times. |
| [ ] | R02 | Align sources to one record per Lahore hour. | Reprocessing the same interval produces no duplicate hours. A sample with overlapping sources shows the fusion rule and the origin of the resulting values. |
| [ ] | R03 | Impute missing inputs using a documented strategy per field. Flag values that cannot be filled and keep missing targets distinct from observations. | A gap test reproduces an imputed value from its source inputs. An outage beyond the supported gap remains marked as missing. |
| [ ] | R04 | Compute hour, day, month, rate-of-change, and rolling-average features. | Reference calculations match stored values for a sample interval. The adopted lag and window lengths are specified in R45. |
| [ ] | R05 | Store raw observations and engineered features in the Hopsworks Feature Store on the free tier. | A query retrieves both records for the same Lahore timestamp. |
| [ ] | R06 | Run the Python feature pipeline hourly. | Consecutive scheduled runs write features under their respective observation hours. |
| [ ] | R07 | Run the same Python feature pipeline for historical backfill and hourly ingestion. | Both modes use the same pipeline entry point. Given identical records and prior history, their feature names, units, and values match. |
| [ ] | R08 | For each hourly forecast issue at time *t*, define the target for each output and horizon *h* as the observed outcome at *t* + *h* hours, for *h* = 1 through 24. Use a target for training only once its observation is available at the training cutoff. Apply the chronological split and issue-time controls in R37 and R45. | A timestamp join reproduces the target valid time for each of the 24 horizons. A sample near the training cutoff shows that unavailable or missing targets are excluded from training and that available targets for shorter horizons can be used when the training method supports them. |
| [ ] | R27 | Perform exploratory data analysis (EDA) on every forecast category before modelling. | The pre-training analysis reports coverage, missingness, distributions, and temporal patterns, and records their implications for each category. |

## Forecasting requirements

The forecast covers AQI, temperature (°C), precipitation amount (mm) and rain probability, relative humidity (%), UV index, and wind speed and direction. For every hourly issue, generate one prediction for each output at each horizon from +1 through +24 hours. Each prediction records its issue time and valid time. The forecasting strategy may vary by model family. Both briefs explicitly prescribe the +24-hour target and reserve the newest 24 rows for forecasting when training that target. The briefs call for 24-hour forecasts on the dashboard and allow separate or joint metric models. AtmosIQ extends the target grid to +1 through +23 and specifies evaluation at every horizon and in aggregate. The reviewed sources do not prescribe a particular multi-horizon training strategy or aggregation rule.

The briefs require at least three model families and scores per metric for RMSE, MAE, and R². AtmosIQ adopts the mentor recommendation to compare all three for each category (source 3), with separate reporting for each output. The 18 category–family comparisons are the adopted project scope.

| Status | ID | Requirement | Acceptance criteria |
|---|---|---|---|
| [ ] | R09 | Train on features and targets from Hopsworks. Compare a statistical model (SARIMAX or Prophet), a classical model (Ridge or Random Forest), and a deep learning model (LSTM) for each category. | The results cover all 18 category–family combinations. Each run records its data window and configuration; the report justifies separate or joint models and identifies the validation choice for each category. |
| [ ] | R10 | Use a chronological training/validation split. | Split boundaries show that all training labels precede validation. The independent final test period is specified in R37. |
| [ ] | R11 | Compare each candidate against a same-hour-yesterday baseline for every output. | On identical valid times, the baseline uses the value 24 hours before each valid time. Rain probability uses prior rain occurrence as a persistence forecast; wind direction uses the prior bearing. |
| [ ] | R12 | Report RMSE, MAE, and R² for each output at each horizon from +1 through +24 hours, with +24 shown explicitly. Also report an aggregate across the 24 horizons for each output and score. Apply the same reporting structure to the Brier score in R39. | Model and baseline tables use matching issue times, valid times, and observed targets at each horizon. The tables score rain amount, rain probability, wind speed, and wind direction individually. They state the aggregation method and weighting, sample counts, units, the rain-event definition, the circular treatment of direction, and reasons for undefined scores. |
| [ ] | R13 | Version models in the Hopsworks Model Registry. Promote a candidate only if it improves on the incumbent on validation data. | Each decision records model versions, validation scores, and the selection metric. A tie or regression retains the incumbent; final test scores do not determine promotion. |
| [ ] | R14 | Train daily and on a Drift Agent request. | A scheduled run and a drift-triggered run each produce evaluation results and a recorded registry decision. |

## Agent requirements

| Status | ID | Requirement | Acceptance criteria |
|---|---|---|---|
| [ ] | R15 | Implement Forecast, Alert, Weather Report, and Drift as four nodes in one LangGraph graph. | A graph trace shows Forecast running after hourly ingestion, followed by Alert and Drift. Weather Report follows the triggers in R19. |
| [ ] | R16 | Persist shared graph state in the Forecast Ledger between runs. | A new process resumes from the preceding run's persisted state. |
| [ ] | R17 | Forecast loads the latest features and best registered model, saves the forecasts to the Feature Store, and passes them to Alert and Weather Report. | A stored issue has a model version, issue time, input timestamp, and a prediction for every output at each valid time from +1 through +24 hours. Both downstream agents receive the same issue. The dashboard can retrieve all 24 predictions for each output from that issue. |
| [ ] | R18 | Alert applies fixed rules across all six categories and tailors messages to the general public, sensitive groups, and outdoor workers. | A triggered rule produces advice for all three audiences. A non-triggering forecast produces no hazard alert. |
| [ ] | R29 | Define hazard thresholds for each forecast category. | Thresholds have documented sources and units; a triggering case and a non-triggering case are evaluated for each category. |
| [ ] | R19 | Weather Report generates a news-style report from forecasts and alerts, daily and after each new alert. | One daily run and one new-alert run each produce a report linked to its source forecast and alert state. |
| [ ] | R20 | Drift compares live and training feature distributions for data drift, and recent realized forecast errors against validation errors for model drift. A threshold breach notifies the team and triggers retraining. | A breach test for each drift type produces an event, notification, and training run. A below-threshold control triggers neither action; replayed events are identified as such. |
| [ ] | R21 | Alert and Weather Report use an LLM API for wording and retain a fallback. Adopted reliability controls include configurable timeouts, bounded retries, response-schema validation where applicable, and deterministic templates. | Under provider timeout or failure, both agents return factual text within the configured retry budget. An invalid structured response falls back to the same input facts. Alert thresholds and forecast values remain unchanged. |

## Automation and monitoring

| Status | ID | Requirement | Acceptance criteria |
|---|---|---|---|
| [ ] | R24 | Schedule hourly ingestion and daily training in GitHub Actions; dispatch extra training on drift. | Workflow run IDs for all three triggers resolve to the corresponding feature records or training results. |
| [ ] | R22 | Log every agent decision. The Forecast Ledger records time, metric, and forecast; the LLM call log records prompt, response, latency, and status for every call, including failures. Drift events record time, metric, drift type, score, threshold, and action. | A trace connects a forecast to its decisions. Sample queries retrieve a successful call, an identifiable failed call with its error status, and a drift event with all required fields. |
| [ ] | R23 | Store forecast, LLM call and failure, and drift logs in the Hopsworks Feature Store. | Historical records remain queryable in Hopsworks after the originating job exits. |

## Dashboard requirements

| Status | ID | Requirement | Acceptance criteria |
|---|---|---|---|
| [ ] | R25 | Deploy the weather-report dashboard on a free host. | The deployed URL renders the dashboard in a signed-out browser without credentials. |
| [ ] | R26 | Display all six forecast categories, the news-style report, an Agent Activity panel with alerts, EDA, model explanations, drift events and metrics, and failed agent calls. | Each forecast view shows hours +1 through +24 from a single issue, with issue and valid times. The activity and monitoring views distinguish no events from a failed data load. |
| [ ] | R28 | Explain predictions with SHAP or LIME. | A dashboard explanation identifies the prediction, model version, and leading feature contributions. |

## Submission requirements

Deadline: January 11, 2027 at 11:59 PM. The submission brief does not specify a timezone.

| Status | ID | Requirement | Acceptance criteria |
|---|---|---|---|
| [ ] | R30 | Submit only the GitHub repository URL. The repository contains the end-to-end automated system, public dashboard URL, and technical report. | From the submitted URL, the dashboard and report are accessible and the documented setup reproduces the forecasting workflow. |
| [ ] | R31 | Report sources, imputation, model choices, issues and fixes, and agent performance. | The report attributes the UV and other data sources, explains coverage limitations and model comparisons, and cites results for alert quality, drift detection, and LLM call failures. Simulated incidents are labelled separately from live events. |

## Engineering recommendations

These practices supplement the assignment. The feature windows in R45 and the independent test period in R37 are adopted AtmosIQ design choices.

| Status | ID | Practice | Acceptance criteria |
|---|---|---|---|
| [ ] | R33 | Store timestamps in UTC and display them in Asia/Karachi. | Converting a displayed forecast back to UTC reproduces its stored timestamp. |
| [ ] | R34 | Configure the study location. | Configuration contains Lahore's coordinates, station identifier where applicable, and display name. |
| [ ] | R35 | Ingest incrementally and resume interrupted runs. | Retrying a partially processed interval fills the missing hours without duplicating completed records. |
| [ ] | R36 | Record data quality for every ingestion cycle. | Each run reports expected and received hours, duplicates, gaps, and imputed counts by field. |
| [ ] | R37 | Use chronological training, validation, and final test periods. Build each issue’s features using only information available at its issue time. Fit preprocessing only on training data and select models on validation data. Exclude from each earlier period any target whose valid time falls on or after the start of the next period. Enforce observation availability timestamps as well as valid-time boundaries when constructing training and evaluation datasets, where availability metadata is obtainable. Document any assumptions or limitations when such metadata is unavailable. | A split manifest and walk-forward checks verify issue-time feature availability and show that training targets precede validation and validation targets precede the final test. Evaluate the held-out test after model selection and keep its results out of selection and promotion decisions. |
| [ ] | R38 | Keep credentials out of source control and logs. | Examples use placeholders; CI and deployment read credentials from secret stores. Repository and log checks find no exposed keys. |
| [ ] | R39 | Score rain probability against observed rain occurrence. | The evaluation reports a Brier score for the model and baseline using the same event definition and timestamps. |
| [ ] | R40 | Recover from upstream and deployment failures. | Tests document the outcome and recovery for API outages, Hopsworks unavailability, LLM failure, an unusable model, and stale inputs. |
| [ ] | R45 | Add 1h, 3h, and 24h lags, 6h and 24h rolling statistics, and cyclical encodings for daily and annual patterns. | A reference series reproduces the lags, windows, and encodings in backfill and hourly runs. Changing records available only after issue time does not change that issue's features. |

## Source references

1. 10Pearls SHINE Cohort 10, *AgentWeather: Project Overview and Technical Requirements* (`AgentWeather_Project_Brief-1.pdf`), pp. 1–3. Assignment scope, technology stack, public submission, and deadline.
2. 10Pearls SHINE Cohort 10, *AgentWeather: Agentic Multi-Metric Weather & AQI Forecasting System* (`AgentWeather_Project_Brief 4.docx`), §§1–9. Data and training pipelines, agent execution order, and dashboard contents.
3. `Instruction.txt` — mentor guidance on three model families per metric and documenting the modelling approach.
4. `Instructions.txt` — mentor clarification permitting free data sources, including model-derived Open-Meteo data and measured OpenAQ data where coverage permits.
5. `Some-QnA.txt` — mentor guidance on historical duration, permitted substitutions, exclusion of paid One Call 3.0, and free UV sourcing for historical and hourly use.
6. *AgentWeather — Engineering & Learning Handbook* (`AgentWeather_Complete_Engineering_and_Learning_Handbook.docx`), ch. 1. Secondary engineering reference and original requirement ID mapping.
7. *Core Concepts Behind an Agentic Forecasting System* (slides, PDF, and PowerPoint speaker notes), slides 4–14. Feature alignment, time-based evaluation, explainability, and reliability.

## Source traceability

The two assignment briefs, the three mentor notes, and the concept slides and speaker notes were reviewed locally. The secondary handbook (source 6) was unavailable for this review. Original materials are kept outside the repository.

| Source | Verified scope and AtmosIQ interpretation |
| --- | --- |
| Briefs 1–2 | Six categories and 24-hour forecasts, hourly ingestion and historical backfill, an explicit +24 target, three model families, chronological validation, persistence comparison, per-metric scores, the agent graph, logging and automation, and the public dashboard and report. The PDF also specifies repository-only submission and a deadline without a timezone. R02–R32 track these obligations alongside the project acceptance criteria, with the additional engineering measures identified below. |
| Mentor notes 3–5 | Comparing the three families per metric is a recommendation. Free source substitutions are permitted. The guidance excludes paid One Call 3.0 and calls for free historical and hourly UV coverage. Roughly six months is the suggested minimum and one to two years the recommended target. R01 and R43 record that guidance and the two-year project choice. |
| Slides and notes 7 | Engineering guidance covers point-in-time features, chronological evaluation, fallback behavior, and explainability. |
| AtmosIQ design | R08 adds horizons +1 through +23 and sets target-availability checks. R12 adds horizon-specific and aggregate reporting. R17 and R26 specify a complete hourly dashboard issue. R21 adds reliability controls. R33–R40 and R44–R45 record engineering practices and evidence, including the held-out test, provenance, rain-event scoring, and feature windows. |

Open source questions include the submission timezone, any later instructions on the hourly dashboard layout, and the handbook's original requirement mapping. The reviewed material established no additional disclosure policy.

## Operational recovery evidence

The recovery and retention change was integrated into `develop` in [PR #47](https://github.com/ikramullahrumi/AtmosIQ/pull/47). The acceptance evidence below covers the tested recovery paths. Hosted recovery and operational model compatibility still require separate verification.

| Requirement | Integrated evidence | Outstanding acceptance evidence |
| --- | --- | --- |
| R16 | A fresh process restores a verified SQLite checkpoint and recovers previously persisted workflow state. Rejected checkpoints leave the working ledger intact. | Recovery and resume on separate hosted runners. |
| R17 | A locally completed issue requires all 192 forecast keys. Retention preserves the latest healthy issue. A retry requires verified private forecast rows before accepting a completion marker. | Hosted Feature Store and Model Registry verification, operational model compatibility, and public/private parity on hosted storage. |
| R22 | Retention keeps historical execution outcomes, provenance and the reference and checksum of a verified private archive. | Hosted activity readback and the full logging acceptance checks. |
| R35 | Repeated restores and interrupted retention are covered by tests. An archive reference and the removal of local forecast rows commit together. | Hosted interruption recovery and sustained checkpoint storage measurements. |
| R40 | Fixtures exercise corrupt and truncated checkpoints, schema and slot mismatches, interruption, active journals and failed replacement. Recovery reports a bounded reason for checkpoint rejection. | Protected hosted recovery and the remaining end-to-end upstream failure scenarios. |

## Dashboard integration evidence

[PR #45](https://github.com/ikramullahrumi/AtmosIQ/pull/45) integrated the five dashboard views and the v2 snapshot reader into `develop`. The dashboard and forecasting dependency locks were exercised together on native Ubuntu and Windows. [Post-merge CI](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/49974006888) passed all four jobs, including 245 tests on each operating system. The dashboard review exercised desktop and narrow layouts, keyboard navigation, and all five data states.

| Requirement | Integrated evidence | Outstanding acceptance evidence |
| --- | --- | --- |
| R17, R26, R44 | The reviewed dashboard reads versioned forecast snapshots and displays the issue, horizon, recorded source and fallback status. Healthy, degraded, stale, partial and unavailable fixture states have distinct presentation. | Hosted readback, hosted public/private parity and operational model qualification. |
| R28 | The dashboard displays verified explanation evidence with its recorded generation and scale. | Attribution limitations remain under issue #43. |
| R40 | Regression fixtures verify source-keyed caching, bounded refresh and preservation of the last verified snapshot after a failed refresh. | Hosted response behavior and remaining upstream recovery checks. |
| R25, R30, R32 | The integrated repository has a documented dashboard entry point and separate platform dependency locks. | A reproducible public host build, signed-out access and a verified end-to-end hosted run. |

## Publication integrity evidence

[PR #49](https://github.com/ikramullahrumi/AtmosIQ/pull/49) integrated the shared handoff and snapshot validation into `develop` at `088a7219a632e8ad9c95bf4d9a6271967f72d2f1`. [Post-merge CI](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/50016867878)

| Requirement | Integrated evidence | Outstanding acceptance evidence |
| --- | --- | --- |
| R17, R26, R44 | Public forecasts derive from the verified private rows for one issue. Fixtures verify all 192 expected keys, explicit partial and degraded states, physical bounds, and matching forecast identity, values, model and provenance. | Hosted round-trip parity and operational model qualification. |
| R22, R23 | The publication path validates activity and verifies durable public readback before recording issue completion. Offline fixtures reject invalid handoffs before publication writes. | Hosted activity readback and Hopsworks verification. |
| R40 | Fixtures cover interruption during valid publication, idempotent replay, rejected mismatches, and preservation of the last healthy issue. | Hosted interruption recovery and end-to-end operational verification. |

## Operational cohort identity evidence

[PR #51](https://github.com/ikramullahrumi/AtmosIQ/pull/51) integrated operational cohort identity validation at `2da94bfcf6250cbcf0ab3dc214f624dba8ff8fad`. All four native post-merge jobs passed. [Post-merge CI](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/50048327021)

| Requirement | Integrated evidence | Outstanding acceptance evidence |
| --- | --- | --- |
| R02, R08, R33 | Each forecast key uses one UTC origin, output and horizon. Equivalent timestamps cannot inflate per-partition coverage or qualify a sparse cohort. Fixtures retain expected UTC window boundaries and valid-time alignment. | Representative prospective cohorts and hosted qualification. |
| R10, R13, R37 | Malformed cohorts stop before adapter invocation or decision publication. Valid cohorts retain cutoff and target-maturity guards, masked comparison targets, and paired support on canonical keys. | Operational model and provider compatibility, hosted registry verification and authorized training. |

## Operational efficiency and health evidence

| Requirement | Offline acceptance evidence | Outstanding acceptance evidence |
| --- | --- | --- |
| R16, R35, R40 | The 31-day checkpoint fixture preserved the latest healthy 192-key issue and archive references through retention and restore. Rejected restoration preserved the existing ledger. | Account-side storage limits, sustained growth, and cross-runner recovery. |
| R05, R17, R23, R24 | Routine publication uses one upsert per feature group with exact readback. Explicit smoke mode retains the duplicate-write probe. Retries verify the same publication identity before completion. | Protected Hopsworks readback and measured hosted request volume. |
| R06, R20, R22, R26, R40 | Execution reports acquisition, forecast and publication health separately. Drift-triggered dispatch checks fresh, healthy, verified same-issue evidence. The dashboard presents the verified issue separately from workflow diagnostics. | Protected runtime verification, compatible operational models, and prospective drift validation. |

## Hosted qualification evidence

| Requirement | Verified scope | Outstanding acceptance |
| --- | --- | --- |
| R05, R07, R44 | One pinned capture and its exact 230-column engineered row passed fresh hosted verification. Repeat-upsert idempotency left one logical feature row. [Hourly run](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52585990224) | Recurring hourly feature production and prospective source compatibility. |
| R06, R24 | Two protected prospective captures and digest-pinned replay passed. The unattended workflow skipped its first late scheduled run before acquisition. [Replay](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52549223543) · [Scheduled run](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52647186322) | Successful scheduled capture, hourly feature writes, daily training and drift-triggered training. |
| R01, R08, R10–R12, R39 | The GFS candidate cohort binds source, grid and delivery evidence. There are 23 mature prospective common baseline keys across temperature and wind and zero at +24 hours. The chronological temperature archive sensitivity remains separately labeled. [Technical report](final-technical-report.md#models-and-evaluation) | Representative prospective coverage at every horizon, coherent historical and live inputs, and verified rain calibration targets. |
| R13, R17 | Hopsworks returned the registered SARIMAX research package with exact checksum and 24 verified Forecast Agent fixture outputs. [Registry run](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52587945408) | A source-compatible current champion, complete hosted issue and operational prediction coverage. |
| R16, R35, R40 | A new runner restored the isolated, checksum-pinned ledger checkpoint. [Recovery run](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52529002797) | Sustained pipeline recovery under the approved prospective workload. |
| R18, R19, R21, R22 | Deterministic hazard decisions and fallback reports remain covered by fixtures. The protected metadata request returned HTTP 403 with sanitized diagnostics. [Groq run](https://github.com/ikramullahrumi/AtmosIQ/actions/runs/52585186284) | Live fact-grounded wording, hosted call evidence and protected service trace. |
| R25, R26, R30, R31, R32 | The public demonstration dashboard is available. The precision fix preserves the local issue cutoff through the exporter. The [technical report](final-technical-report.md) links evidence by scope. [Dashboard](https://atmosiq-shine.streamlit.app/) | A current verified live feed and a linked full hosted operational trace. |
