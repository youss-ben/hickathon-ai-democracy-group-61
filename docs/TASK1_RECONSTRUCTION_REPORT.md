# Task 1 controlled reconstruction report

> Update 2026-11-29: Semantic Student C now has verified pointwise live inference;
> see `docs/TASK1_LIVE_INFERENCE.md`. The LightGBM v2/v3/v4 bundles were later retrained on the 8 GB
> laptop with a bitwise-equivalent low-memory implementation; they approximate but do not exactly
> reproduce the historical CSVs (see `docs/TASK1_LOWMEM_RECONSTRUCTION.md`).

Date: 2026-11-28

Branch: `senghak`

Objective: recover historical fitted models and test reproducibility without
optimization, leaderboard activity, hidden-target inference or score-based
stack deployment.

## Outcome

| Pipeline | Source | Result | Historical prediction comparison |
|---|---|---|---|
| Combined v4 / `team_sub04_combined` | `58842a1` | Phase 1 recovered; full run stopped at TF-IDF because 8 GB hardware entered sustained swap thrashing | No reconstructed final prediction; reproduction incomplete |
| LightGBM v2 / `team_sub02_lgbm` | `8142a88` | Phase 1 recovered exactly; full Phase 2 not repeated because it is the same infeasible TF-IDF stage | Phase 1 cache: MAE/RMSE/max error 0, Pearson 1 for both targets |
| LightGBM v3 / `team_sub03_lgbm` | `dd89c32` | Phase 1 recovered; no frozen v3 Phase 1 cache; full Phase 2 not repeated because it is the same infeasible TF-IDF stage | No reconstructed final prediction; reproduction incomplete |
| Semantic student C | `c7ea531` | Full fitted bundle recovered successfully | Reconstructed `sub_04_semantic.csv` is byte-for-byte identical to the historical file |

No historical artifact was overwritten. Each reconstruction is isolated below
`models/reconstructed/`; generated predictions are isolated below
`submissions/reconstructed/`.

## Shared historical LightGBM Phase 2

The v2, v3 and v4 commits have different weak-target constructors but share the
same Phase 2 implementation, except that v4 replaces row-wise KFold with
GroupKFold by exact `clean_text`.

Verified common configuration:

- Load `x_train_final` and, in weak-supervision mode, retain
  `nrc_word_coverage >= 0.50` and `log_n_words >= 2.0`: 681,058 rows.
- Sample weight: NRC coverage multiplied by a clipped length factor.
- Tabular inputs: numeric dataset features and derived date/source/interactions.
  Columns prefixed `nrc_` or `ctx_`, plus derived names containing `nrc`, are
  removed. Other proxy-related rhetoric and punctuation columns remain.
- Word TF-IDF: 50,000 features, 1–2 grams, `min_df=3`, sublinear TF, float32.
- Character TF-IDF: 25,000 `char_wb` features, 3–5 grams, `min_df=5`,
  sublinear TF, float32.
- Ridge: alpha 3.0, `lsqr`; one OOF matrix and one full multi-output refit.
- LightGBM per target and fold: regression/RMSE, learning rate 0.05,
  63 leaves, `min_child_samples=50`, row and column subsampling 0.8,
  1,500 trees, 40-round early stopping, fold seeds `42 + fold`.
- Closed-form affine calibration uses OOF weak targets and predictions.
- Inference averages the five fold models, applies the saved calibrator, then
  blends in the Phase 1 proxy with weight `0.5 * nrc_word_coverage`.

Verified source continuity: `predict.py`, `features.py` and `config.py` are
unchanged across commits `8142a88`, `dd89c32` and `58842a1`.

Assumptions not recoverable from Git:

- the literal historical command line;
- whether any non-default CLI argument was used;
- historical Python and package versions;
- LightGBM fold best iterations and calibrator values.

The repository defaults—five folds, TF-IDF enabled, no `--max-rows`, no
external target file—were used for the v4 attempt. A row cap was not introduced
because it would create a distinct model.

## Combined v4

### Verified configuration

- Commit: `58842a1ca51329607c68399c773fe95b96828088`.
- CV: five-fold GroupKFold keyed by exact `clean_text` hashes.
- Valence signals: negation-corrected NRC mean, non-neutral NRC balance,
  extreme-context balance, native framing balance, English framing balance,
  thanks/cooperation/confrontation balance.
- Valence weights: `[0.28, 0.18, 0.14, 0.16, 0.12, 0.12]`.
- Arousal signals: NRC mean, high-arousal fraction, log-transformed exclamation
  plus repeated punctuation, and negative log speech length.
- Arousal weights: `[0.32, 0.18, 0.26, 0.24]`.
- Robust scaling: 5th–95th percentile, clipped to ±4.
- Per-parliament standardization; target SD 0.125 valence and 0.105 arousal.

### Attempt and feasibility

The exact default command was started against the full dataset. Phase 1
completed and saved:

```text
models/reconstructed/team_sub04_combined/unsupervised_va.joblib
SHA-256 5c1a056f709a287b81184cfcc410be2c89eb2547b8bbefd7ce3e983df85a2c71
```

The run was interrupted during word/character TF-IDF construction after about
10.5 minutes. The process had completed only about 5m42s of CPU work while
macOS performed approximately 158 GiB of cumulative swap-out traffic.

Measured/estimated memory contributors:

- base pandas DataFrame: approximately 1.13 GiB;
- final combined sparse TF-IDF matrix: approximately 3.2 GiB;
- vectorizer construction requires additional transient count/vocabulary
  structures, exceeding practical capacity on this 8 GB machine.

Conclusion: the unchanged full-data v4 training implementation is not
computationally practical on this MacBook Air. It may be feasible on a machine
with materially more RAM. No final prediction was generated, so historical
MAE/RMSE/Pearson/max-error comparison is unavailable.

The precise partial status is recorded in
`models/reconstructed/team_sub04_combined/RECONSTRUCTION_STATUS.json`.

## LightGBM v2

### Verified configuration

- Commit: `8142a8807013a0d761a9ee133484a53c8dbd33e9`.
- CV: shuffled five-fold KFold, seed 42; duplicate texts are not grouped.
- Valence: nine robust-scaled signals followed by oriented PCA-1.
- Arousal: ten robust-scaled signals followed by oriented PCA-1.
- Robust scaling/clipping: 5th–95th percentile, ±5.
- Per-parliament standardization; target SD 0.12 valence and 0.11 arousal.

The Phase 1 constructor was rebuilt from the exact Git object and saved to:

```text
models/reconstructed/team_sub02_lgbm/unsupervised_va.joblib
SHA-256 f58428416dc9e069c2bf41417d0dade9a44d9a99e832a02f4b11c2e850430f23
```

Applying it to the competition test set reproduces
`data/cache/experiments/youssef_phase1_test.parquet` exactly for both targets:

| Target | MAE | RMSE | Pearson | Max absolute difference |
|---|---:|---:|---:|---:|
| Valence | 0 | 0 | 1.0 | 0 |
| Arousal | 0 | 0 | 1.0 | 0 |

This identifies that cache as the v2 Phase 1 output and strongly verifies the
full-data v2 proxy configuration. It does not recover the Ridge or LightGBM
models. Repeating the identical memory-infeasible Phase 2 was not scientifically
useful and was not attempted.

## LightGBM v3

### Verified configuration

- Commit: `dd89c323a7f3217bb8ca703adb67556e6f0d7c7c`.
- CV and Phase 2: identical to v2.
- Valence: eight robust-scaled signals followed by oriented PCA-1.
- Arousal: six robust-scaled signals with fixed positive weights
  `[0.42, 0.20, 0.16, 0.10, 0.06, 0.06]`; no arousal PCA.
- Valence clip ±5 and target SD 0.12; arousal clip ±4 and target SD 0.085.
- Per-parliament standardization.

The Phase 1 constructor was rebuilt and saved to:

```text
models/reconstructed/team_sub03_lgbm/unsupervised_va.joblib
SHA-256 03e862c6ac3b9a5bf8d073a7df828e1dd6f56eceb00cbedab11f069c6b6d32c8
```

No frozen v3 Phase 1 cache exists for an exact comparison. The full Phase 2 was
not attempted because its dataset and TF-IDF implementation are identical to
the failed v4 stage. No final prediction was generated.

## Semantic student C

### Verified configuration

- Source is byte-equivalent to commit
  `c7ea531c379408536f5b36cfece2b94a5a0cd47d`.
- Theory proxy B is fitted on all 869,896 training speeches.
- Training sample: 75,000 speeches per parliament, 300,000 total, seed 42.
- Grouping: exact `clean_text`.
- Features: deterministic hashed word 1–2 grams with `2**20` dimensions,
  sublinear TF-IDF, plus 50 standardized supplied GloVe features scaled by 0.2.
- Weighted multi-output Ridge, `lsqr`, alpha 1.0.
- Five grouped OOF fits followed by one full refit.
- Historical candidate selection: D for valence, C for arousal.
- Calibration: winsorize/rematch to `team_sub03_lgbm` moments, then clip to
  `[0.02, 0.98]`.

Alpha 1.0 is verified by the frozen historical diagnostics. It was not retuned.

### Recovered bundle

```text
models/reconstructed/semantic_student_C/semantic_student.joblib
models/reconstructed/semantic_student_C/theory_proxies.joblib
models/reconstructed/semantic_student_C/training_sample_ids.npy
models/reconstructed/semantic_student_C/semantic_oof_predictions.npy
models/reconstructed/semantic_student_C/raw_test_predictions.npy
models/reconstructed/semantic_student_C/candidates_test.parquet
models/reconstructed/semantic_student_C/reconstruction_report.json
submissions/reconstructed/sub_04_semantic.csv
```

Runtime was approximately 296 seconds. Maximum resident set size was about
1.74 GB; reported peak memory footprint was about 3.47 GB. The run is feasible
on this MacBook Air.

All reconstructed B/C/D raw candidate columns are exactly equal to the frozen
`candidates_test.parquet`. The reconstructed submission has the same SHA-256 as
the historical submission:

```text
eb8585bbbe850148363c48cb8526fcb082fb669eb036327a3063347ddc298678
```

CSV-parsed numerical comparison:

| Target | MAE | RMSE | Pearson | Max absolute difference |
|---|---:|---:|---:|---:|
| Valence | 7.47e-18 | 2.10e-17 | 1.0 | 1.11e-16 |
| Arousal | 1.48e-17 | 2.87e-17 | 1.0 | 1.11e-16 |

The sub-ULP differences arise only when the identical CSV strings are parsed
back to floating point; the files themselves are byte-identical. Historical
reproduction is successful.

The reconstruction entrypoint is `src/experiments/reconstruct_semantic.py`. It
refuses to overwrite an existing bundle.

## Current reproducibility decision

- Semantic student C: **reproducible and recovered**.
- LightGBM v2: **Phase 1 reproducible; fitted Phase 2 missing**.
- LightGBM v3: **Phase 1 reconstructed; fitted Phase 2 missing**.
- Combined v4: **Phase 1 reconstructed; exact full training infeasible on 8 GB**.

The saved final CSV remains preserved, but the 0.36 valence model and the v2/v3
arousal constituents still cannot perform new-speech inference.

No leaderboard-score-based stacking was implemented or executed. Recovering the
semantic student does not authorize deployment of the historical stack.

## Minimal next step

Use a higher-memory environment to run the unchanged historical LightGBM
commands sequentially and compare each result to its frozen submission. If only
this MacBook Air is available, a memory-engineered TF-IDF construction may be
possible, but it must be treated as a separate controlled reconstruction and
must prove feature-matrix and prediction equivalence. Reducing the row count or
changing TF-IDF/model parameters would not be a historical reproduction.
