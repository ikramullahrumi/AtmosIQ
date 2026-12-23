# Benchmark artifacts

Baseline, SARIMAX and Random Forest reports publish a generation under `runs/<id>/` in their output directory. Each generation contains its model, validation predictions, report and `manifest.json`. Baseline generations contain both climatology and persistence predictions. The manifest binds the dataset and archive acquisition evidence, model configuration and applicable feature schema, evaluation policy and partitions, expected validation keys, artifact SHA-256 digests and the comparison generation identity. The baseline model records the persistence lag in its configuration. Publication time lives in `current.json` and is separate from the generation identity.

The writer prepares and checks the generation in a temporary directory on the same filesystem. It renames the completed directory into `runs/`, then atomically replaces `current.json`. Interrupted scoring exposes no new current generation. An interruption after the directory rename can leave a complete generation that can be verified explicitly by ID. Repeating identical publication reuses that generation. Readers resolve the pointer once and verify the referenced manifest, files, policy and all ordered validation keys. If concurrent publishers succeed, the last pointer replacement wins. This local design relies on same-filesystem renames and retains old generations. It provides no power-loss durability or distributed locking.

Archived reports without an evaluation protocol field belong to `lahore-retrospective-v1`. The current [scientific evaluation protocol](evaluation-protocol.md) uses separate `artifacts/scientific-v2/` directories. Readers require matching protocol versions throughout a comparison chain.

## Read and compare

Use the verifier from the repository root in the activated Python environment. It checks an existing generation without fitting a model or recalculating scores. The example assumes `artifacts/scientific-v2/sarimax` already has a published generation. Add `--id` to select a known generation. SARIMAX accepts `--baseline-id` and Random Forest accepts `--benchmark-id` to pin an expected comparison. Without a pin they use the comparison directory's current pointer. Comparison readers verify the archive, partition, policy, artifacts and keys before scoring. Publication checks that the copied comparison forecasts match that verified parent.

```powershell
python -m atmosiq.benchmarks verify --family sarimax --output-dir artifacts/scientific-v2/sarimax
```

Treat the expected generation ID or local pointer as trusted metadata. SHA-256 detects changes relative to that evidence. Publisher authentication and coordinated replacement of the pointer, manifests and artifacts require a separate trust mechanism. Verification checks hashes and metadata without deserializing Joblib models. Load Joblib files only from a trusted source.

## Adopt a legacy benchmark

Existing flat artifacts stay in place. To use them as comparison inputs, adopt them into a benchmark output directory using a JSON mapping of filenames to independently trusted, previously recorded SHA-256 digests. Include the model, `validation-predictions.csv.gz` and `validation.json`. The baseline plot is optional. Keep the trusted digest file with the existing private evidence.

```powershell
python -m atmosiq.benchmarks adopt --family baselines --source artifacts/baselines --output-dir artifacts/adopted/baselines --hashes artifacts/trusted-baseline-digests.json --history artifacts/lahore-full/dataset.json --manifest artifacts/lahore-full/audit/manifest.json
```

For SARIMAX, use `--family sarimax --comparison artifacts/adopted/baselines`. For Random Forest, use `--family random_forest --comparison artifacts/adopted/sarimax`. Both also accept `--comparison-id`. Adoption verifies source bytes, exact prediction keys and copied comparison values. It records `adopted_legacy` to reflect when integrity metadata was established. It leaves archived results and final-test isolation intact.
