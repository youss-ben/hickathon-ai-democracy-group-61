# Task 1 Phase 1 — Freeze and artifact recovery

Captured on 2026-11-28 from branch `senghak` at commit
`796ec2c5d1f97181ba7e2e80b6de25d20e8d14bb`.

This phase freezes evidence; it does not retrain, rescore, upload, deploy or alter
any historical prediction or model artifact. The historical leaderboard-score
stack is recorded for provenance only and remains blocked pending organizer
clarification.

## 1. Preservation status

- All 28 prediction CSVs remain unchanged in `submissions/`.
- All three experiment caches remain unchanged in `data/cache/experiments/`.
- `submissions/candidates/diagnostics.json` remains unchanged.
- `models/short_valence.joblib` remains unchanged. It is not part of the final submission.
- SHA-256 values are frozen in `docs/TASK1_PRESERVED_ARTIFACTS.sha256`.
- Machine-readable final lineage, configurations, environment and recovery requirements are in
  `docs/TASK1_ARTIFACT_MANIFEST.json`.

The checksum inventory detects later changes but is not an off-machine backup.
Before moving or sharing artifacts, copy them to a new location and verify the
checksums; never replace the current files.

The final submission is:

```text
submissions/candidates/sub_12_best_V_comb_A_stack.csv
SHA-256 da4a6fb1e051db48e6ff7cb7a0a8fe3162ed347f67e865b1d63f3a133f9d7701
372,812 rows × 3 columns
```

Its valence column is exactly `team_sub04_combined.csv` valence. Its arousal
column is exactly `sub_06_stack.csv` arousal. No script currently assembles this
final file.

## 2. Exact recovery request for teammates

Ask the teammate who ran each model to send a **new directory or archive per
submission**. They must not copy files back into the current `models/` root,
where identically named artifacts from different runs would overwrite each
other.

Recommended recovery layout:

```text
recovered_task1_artifacts/
├── team_sub02_lgbm/
├── team_sub03_lgbm/
├── team_sub04_combined/
└── semantic_student_C/
```

### 2.1 `team_sub04_combined` — highest priority

Request these exact fitted files:

```text
metadata.json
unsupervised_va.joblib
tfidf_ridge.joblib
lgbm_valence_chunks_weighted_mean.joblib
lgbm_arousal_chunks_weighted_mean.joblib
```

Also request:

- the literal training and inference command lines;
- the complete console log, including fold iterations and OOF metrics;
- `python --version` and `pip freeze` or the conda environment export;
- operating system and CPU architecture;
- SHA-256 values for every artifact and the original output CSV;
- confirmation of the Git commit used, expected to be `58842a1`;
- confirmation of any non-default `--folds`, `--max-rows`, `--no-tfidf`,
  `--weak-supervision`, input path or model directory argument.

The repository-default commands would have been approximately:

```bash
python3 -m src.modeling.train \
  --train data/parquet/x_train_final.parquet \
  --models-dir <isolated-model-directory> \
  --folds 5

python3 -m src.modeling.predict \
  --input data/parquet/x_test_final.parquet \
  --output <original-output.csv> \
  --models-dir <isolated-model-directory>
```

These are reconstructed defaults, **not verified historical commands**. The
teammate must provide the commands actually run.

### 2.2 `team_sub03_lgbm`

Request the same five fitted files and execution metadata. Ask for confirmation
that commit `dd89c32` was used. This run predates GroupKFold and is retained as a
historical arousal constituent only; it is not approved for deployment.

### 2.3 `team_sub02_lgbm`

Request the same five fitted files and execution metadata. Ask for confirmation
that commit `8142a88` was used. This run is also a historical arousal
constituent only and is not approved for deployment.

### 2.4 Semantic student C

Request:

```text
semantic_student.joblib
training_sample_ids.npy          # or an ordered CSV/Parquet equivalent
raw_test_predictions.npy         # before whole-test standardization
semantic_calibration.json        # raw means/SDs and final target moments
```

An equivalent bundle is acceptable if it contains the fitted
`TfidfTransformer`, `StandardScaler` and multi-output `Ridge` model. Also ask
for the exact command, log and dependency versions.

Known settings to confirm are:

- 300,000 rows, 75,000 per parliament;
- seed 42;
- Ridge alpha 1.0;
- hashed word unigrams/bigrams with `2**20` features;
- 50 supplied GloVe features scaled by 0.2;
- exact-`clean_text` grouping.

The current code never saved this fitted student, so the artifact may not exist.
If it does not exist, record that fact explicitly rather than recreating it
silently.

## 3. Would recovery reproduce the historical predictions?

| Recovery result | Full historical CSV | Consistent new-speech inference |
|---|---|---|
| Saved prediction CSVs only | Yes, by copying/combining existing columns | No |
| Exact `team_sub04` bundle + environment | Expected yes, subject to a full-test equality check | Yes for the single teammate pipeline |
| `sub02`/`sub03` bundles only | Expected yes for those constituent files | Yes for each constituent, but not for the final ensemble |
| Semantic fitted model only | Not exactly: historical whole-test calibration constants are also required | No until calibration is frozen |
| All four bundles + raw/calibration statistics | Expected yes for all constituents | Technically sufficient, but the historical score-based stack remains blocked by competition rules |

Joblib files are version-sensitive. Recovery is not considered successful merely
because files exist: each recovered bundle must load in its recorded environment
and reproduce the corresponding saved CSV in exact ID order. Prefer exact value
equality; any floating-point tolerance must be stated and justified.

## 4. Batch-dependent transformations

The following operations prevent a stable pointwise prediction for new speeches:

1. `src/experiments/run.py:126-130` standardizes every candidate over the complete
   current test batch.
2. `src/experiments/stack.py:32` standardizes each constituent over the complete
   current batch before weighting.
3. `src/experiments/metrics.py:63-75` winsorizes and rematches moments using means
   and standard deviations recomputed on the current batch.
4. `src/experiments/short_valence.py:119-136` reranks an eligible subset and
   redistributes values already present in that batch. This is historical and not
   part of the final file.
5. `src/experiments/variants.py:31-53` performs current-batch and
   current-parliament normalization. These variants are historical and not final.

The current `src/modeling/predict.py` path for `team_sub04` uses saved training
statistics and calibrators and is pointwise once its artifacts exist. It is the
cleanest canonical live-assessment candidate if approved by the organizers.

For any future ensemble, calibration constants must be explicit immutable
configuration values fitted on a declared reference dataset. Inference must not
re-estimate them from the incoming 10,000 speeches.

## 5. Current environment

This environment can read the current Parquet, CSV and `short_valence.joblib`
files. It is not evidence of the historical training environments.

```text
Platform:      macOS-26.5.2-arm64-arm-64bit
Python:        3.12.6
numpy:         2.4.4
pandas:        2.3.3
pyarrow:       25.0.1
scikit-learn:  1.9.0
scipy:         1.17.1
lightgbm:      4.7.0
joblib:        1.5.3
openpyxl:      3.1.5
```

Historical dependency versions must come from the teammates; the root
`requirements.txt` contains lower bounds and cannot reconstruct an environment.

## 6. Minimal Phase 2 implementation plan

No leaderboard-score stack is to be implemented until an organizer answers
whether numerical use of leaderboard scores for stacking is allowed.

### Path A — preferred before rule clarification

1. Recover `team_sub04_combined` into a new isolated directory.
2. Verify its hashes, loadability and exact full-test replay.
3. Add one Task 1-only inference entrypoint that loads that frozen bundle and
   predicts both targets.
4. Run it twice on `data/samples/sample_x_test.csv`; verify ID order, finite
   predictions, batch invariance, deterministic output, runtime and memory.
5. Document that this is the reproducible live pipeline. Do not claim that it
   reproduces the final 0.59 arousal stack.

### Path B — only if the organizer approves the historical stack

1. Recover and verify all four constituent bundles.
2. Freeze constituent normalization and final calibration constants from the
   historical reference predictions.
3. Implement the recorded fixed coefficients without consulting leaderboard
   services or recomputing batch moments.
4. Require a full-test replay against `sub_12` before using it live.

### Fallback if original artifacts cannot be recovered

1. Do not claim historical reproducibility.
2. With explicit approval, perform one controlled reconstruction of the
   single `team_sub04` pipeline from commit `58842a1`; this is consolidation,
   not hyperparameter search. Compare it against the frozen CSV and disclose any
   discrepancy. This step would involve retraining and is outside Phase 1.
3. If retraining is not approved or cannot finish safely, use the existing
   artifact-free NRC/A6c proxy pipeline as the live demonstration. It will be
   reproducible but must not be represented as the 0.36/0.59 final model.

The Phase 2 implementation should remain limited to one inference module, one
small immutable configuration/manifest and a few direct smoke checks. No CI/CD,
service layer, deployment framework or Task 2 change is warranted.

## 7. Phase 2 gate

Phase 2 may proceed now only for:

- receiving artifacts into new isolated directories;
- verifying their hashes and loading them without inference changes;
- implementing and testing a non-stack `team_sub04` inference path after that
  bundle is verified.

Phase 2 may **not** implement or deploy the score-based stack until organizer
clarification is recorded. If `team_sub04` cannot be recovered, return for
approval before any reconstruction training.
