# Lahore LSTM forecasting

The joint LSTM is the third forecast family implemented for local `lahore-scientific-v2` research. It emits eight outputs at horizons +1 through +24 and compares them against climatology, persistence, SARIMAX and Random Forest on common keys. The pinned Random Forest generation and all ancestors must verify against the same frozen archive, acquisition evidence, and UTC partitions. Full-archive LSTM scores and independently observed forecast accuracy remain pending. [Evaluation protocol](evaluation-protocol.md)

## Inputs and architecture

Each example uses 48 hourly rows ending at the origin. The recurrent inputs, in order, are AQI, temperature, total precipitation, liquid rain, humidity, UV, wind speed, wind-direction sine and cosine, their nine missingness bits, and a history-present bit. Calm observations have no direction vector. The sequence is gathered from a single hourly array in bounded batches. Earlier missing hours are padded with the fitting medians, missing bits, and a zero presence bit. The pipeline retains every comparison origin.

Observed features are centered on fitting-only medians and scaled by fitting-only population standard deviations, with unit scale for constant or unavailable fields. The separate eight decoder inputs are horizon divided by 24, daily sine and cosine, annual sine and cosine, solar elevation divided by 90, daylight, and deep-night status. They describe the forecast valid time and are computed from known calendar and site geometry. Historical environmental inputs use the retrospective valid-time policy. Provider publication timing remains unresolved.

A one-layer batch-first LSTM encodes the history. The final state is concatenated with each horizon's deterministic decoder inputs. A 32-unit ReLU layer projects to nine channels for the eight outputs. Wind direction has two channels and receives one output weight. The two candidates have 32 and 64 recurrent units, evaluated in that order.

Both use 12 fixed epochs with seeded batch permutations, batch size 128, AdamW at 0.001, beta values 0.9 and 0.999, epsilon 1e-8 and weight decay 0.01. AMSGrad, fused and foreach optimizers, and dropout are disabled. Weights are initialized uniformly on [-0.1, 0.1] with zero biases. CPU fitting uses seed 20261211, two Torch intra-operation threads, and deterministic algorithms. Comparison outcomes do not control fitting or selection.

## Training and selection

For output o, the loss is the mean of its per-key errors over its finite, chronologically eligible fitting targets. Compute loss only after indexing the target mask. The batch objective averages the available output means with equal weight, renormalizing over active outputs. A batch without active targets is skipped and recorded. Nonfinite losses and gradients stop the fit.

- AQI, temperature, humidity, UV, and wind speed use Huber loss with delta 1 on fitting-standardized targets. Precipitation uses the same loss on standardized `log1p` amounts, with `expm1` and a nonnegative clamp at decoding.
- Rain uses binary cross-entropy with logits for the 0.1 mm liquid-rain event. Its fitting-origin cutoff has the extra 24-hour purge before calibration. Fit one logistic sigmoid on each frozen candidate's calibration logits using L2 strength 1 and LBFGS. The sigmoid is used only if its Brier score strictly improves on raw probabilities in the selection block. Both probabilities must be finite over eligible selection keys.
- Direction uses half of one minus the dot product between the target unit vector and the predicted vector divided by its norm floored at 1e-6. The shared near-zero vector rule applies when decoding. Scientific v2 screening uses the reference calm mask and requires a finite direction on eligible keys. Comparison forecasts also apply the shared predicted-calm speed mask.
- Forecasts use the shared output bounds and the same Lahore deep-night UV geometry as the other families.

Origins and target valid times stay within each declared split. Normalize continuous targets using fitting-only means and population standard deviations over eligible issue–horizon keys. Require finite predictions for all eligible selection keys. Compute each output's selection score as the equal-horizon mean of RMSE, wrapped RMSE, rain Brier, or wet/dry balanced precipitation squared error. An output rank is one plus the number of candidates with strictly lower score. Sum all eight ranks and choose Compact on an exact tie. Retain per-horizon coverage, ranks, and calibration decisions. Compare the fitted selected candidate without a refit.

## Installation and verification

Install the pinned PyTorch CPU wheel in the existing Python 3.13 environment, then the project extra. The Windows fixture environment used PyTorch 2.15.0+cpu. [PyTorch CPU installation](https://pytorch.org/get-started/locally/)

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
python -m pip install '.[dev,forecast,forest,lstm]'
$fixtureRoot = 'artifacts/lstm-fixtures-' + [guid]::NewGuid().ToString('N')
python -m pytest -q -s --basetemp=$fixtureRoot tests/unit/test_lstm.py
```

The fixture check repeats the two-candidate fit and verifies identical model tensors, calibrated parameters, forecast rows, and missing masks. Runtime measurements are part of each generation's report, so generation identities can differ between equivalent reruns. The publisher records JSON architecture, feature schema, preprocessing, transformations, calibration, configuration and parent identity alongside checksummed tensor weights. Reload uses CPU mapping, strict state keys, and `torch.load(..., weights_only=True)`. The report verifies every comparison forecast before publication. A failed publication preserves the previously valid generation pointer. [PyTorch weight loading](https://docs.pytorch.org/docs/2.15/generated/torch.load.html)

## Proposed full-archive experiment

After execution approval, run the frozen archive with the verified Random Forest parent. Budget 75 minutes for the supervised end-to-end run and 45 minutes for candidate fitting, calibration and screening, with a sampled 2 GiB process-memory guard. Use a supervisor to enforce the total ceiling through parent checks, scoring, reload and publication. The candidate loop checks its own time and memory budget. An incomplete candidate plan cannot enter publication.

```powershell
python -m atmosiq.lstm_report `
    --history artifacts/lahore-full/dataset.json `
    --manifest artifacts/lahore-full/audit/manifest.json `
    --benchmarks artifacts/scientific-v2 `
    --parent-id 72085b332c92ac587525b85102d495c07354724d7330b6b5d657e4112abe4be2 `
    --output-dir artifacts/scientific-v2/lstm
python -m atmosiq.benchmarks verify --family lstm --output-dir artifacts/scientific-v2/lstm
```

The planned comparison contains 357,024 provisioned keys. The report records per-horizon and dedicated +24 results, paired and eligible counts, RMSE, MAE, R², circular direction scores, rain Brier and reliability, wet/dry precipitation, physical constraints, candidate evidence, and checksum and reload verification. The forecast-evaluation partition stays sealed. This advances R08–R12, R37 and R39 for local research. Hosted training, model promotion, and independent forecast evaluation remain open.
