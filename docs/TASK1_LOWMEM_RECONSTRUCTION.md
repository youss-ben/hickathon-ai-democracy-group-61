# Task 1 — Low-memory reconstruction of the historical LightGBM pipelines

Date: 2026-11-29 · Branch: `senghak` · Machine: MacBook Air, 8 GB RAM, 8 cores, no cloud resources

## 1. Summary

- All three historical LightGBM pipelines were retrained on the full data on the 8 GB laptop:
  - v4 (`team_sub04_combined`, commit `58842a1`)
  - v2 (`team_sub02_lgbm`, commit `8142a88`)
  - v3 (`team_sub03_lgbm`, commit `dd89c32`)
- Training used the original data, features, hyperparameters, seeds and folds.
- Every fitted artifact is saved under the historical file names.

On this machine, the low-memory implementation is **bitwise identical** to the original
scikit-learn code. This is proven on subsamples small enough for the original code to run (§3).

None of the three reproduces its historical submission **exactly**. Every row that matches
bit for bit is a prediction clipped to 0.02 or 0.98:

- v2, v3 and v4 arousal agree with history closely and without systematic bias: Pearson
  0.980–0.996, mean differences ≤ 0.004. The residual is 15–30× larger than the effect of
  thread count alone on this machine (§5). Its cause cannot be pinned down without the
  teammates' environment.
- v4 valence differs **systematically**: the historical column is approximately an affine
  transform of the reconstruction. The cause lies outside the code in Git (§4.2).

The reconstructions therefore count as **faithful approximate reconstructions, not exact
reproductions**.

## 2. Cause of the original memory failure

The historical `fit_tfidf_ridge_oof` hit two independent memory walls on 681,058 speeches.

### 2.1 TF-IDF fit

`CountVectorizer._count_vocab` (scikit-learn 1.9) first builds the **unpruned**
document–term matrix over *every* distinct n-gram. Only then does it apply `min_df` and
`max_features`. The indices live in a Python list at 8 bytes per entry, then in an int
array, then in a float32 CSR.

Measured:

| Analyzer | Unpruned nonzeros per speech | Unpruned total | Distinct terms passing `min_df` | Kept |
|---|---:|---:|---:|---:|
| Word 1–2-grams | 102 | ≈ 69 M | 1,513,904 | 50,000 |
| Character `char_wb` 3–5-grams | 579 | ≈ 394 M | 340,202 | 25,000 |

The character pass alone needs about 3.2 GB for the Python index list, plus about 1.6 GB
of values, plus about 1.6 GB of int32 copies and a 1.6 GB float32 matrix. That is
roughly 8 GB before pruning. It runs while the full DataFrame (1.1 GB) and the word
matrix are also in memory. This is where the earlier run thrashed swap, with about
158 GiB swapped out.

### 2.2 Ridge folds

The final matrix has 498,985,687 nonzeros, about 4 GB. For each fold,
`Ridge(solver="lsqr").fit(X[tr], y, sample_weight)` holds all of the following at once:

- the full X;
- the fold copy `X[tr]`, at 80%;
- a `copy_X` copy made in `_preprocess_data`;
- the √w-rescaled copy made in `_rescale_data`.

On top of that, every scipy float32 × float64 matrix–vector product converts the whole
data array to float64. In total this is about 14 GB per fold, so it would have failed
even if the TF-IDF fit had succeeded.

## 3. Method and equivalence proof

Phase 1 targets, tabular features, folds, the LightGBM loop, calibration and `predict.py`
are executed from each commit's own `src/modeling/train.py`, extracted with `git show`.
Only the two memory-bound computations were re-implemented, using scikit-learn's own
internal functions:

1. **Streaming TF-IDF.**
   - **Pass 1:** each 25k-speech chunk is counted with the same `_count_vocab`. The
     chunk's term, term frequency, document frequency and first-seen position are spilled
     to Parquet, then aggregated in 8 hash buckets.
   - **Vocabulary selection:** `_sort_features` and `_limit_features` are repeated on the
     identical float32 term-frequency array, using the same `argsort` call.
   - **IDF:** computed with the code of `TfidfTransformer.fit`.
   - **Pass 2:** chunks are counted with the fixed vocabulary, and each row's entries are
     restored to the original first-seen order. The same `TfidfTransformer.transform` is
     then applied; it works row by row.
   - The result is written into disk-backed arrays of pre-computed size.
2. **Masked Ridge.**
   - The same call sequence: `_check_sample_weight`, `_preprocess_data`, `_rescale_data`,
     then `_get_rescaled_operator` and `scipy lsqr`, with α = 3, tol = 1e-4 and float32
     damping.
   - One √w-rescaled matrix is built row-block by row-block with the same
     `dia_array @ X` operation, and stored on disk.
   - Each fold sees it through a zero-copy row mask:
     - matrix–vector products are computed per row block, so each row's dot product is
       unchanged;
     - transpose products accumulate in place with `csc_matvec` in original row order,
       so non-fold rows add exact zeros.
   - Blocks are read with sequential file reads, which is 6× faster than memory-map page
     faults.

Equivalence tests, run on this machine against the native code (`equivalence` stage):

| Test | Scope | Result |
|---|---|---|
| E1 TF-IDF | 30,000 speeches, 4,000-row chunks | Vocabularies, IDF bits, CSR `indptr`, `indices` and data bits **identical**; fitted attributes identical |
| E2 Ridge | Same matrix, one fold fit and the full fit | `coef_` and `intercept_` **bitwise identical**; iteration counts identical; also re-verified with 1 M-nonzero blocks |
| E3 end to end | Historical `train_pipeline` (v4) vs this pipeline on the same 40,000-row training file; predictions on 20,000 test speeches | Predictions, calibrators, OOF metrics and feature columns **identical** |

The v2 end-to-end test (E3 v2) was stopped before completion to free memory for the full
v4 run. The v2 path differs only in Phase 1 and the fold generator, and both run as
historical code.

## 4. Full-data results

### 4.1 Resources

| Stage | Wall time | Peak RSS |
|---|---:|---:|
| Phase 1 and features (per version) | < 1 min | 1.8 GB |
| TF-IDF pass 1 and pass 2 (shared by all versions) | 13 min | 1.85 GB |
| √w-rescaled matrix (shared) | < 1 min | — |
| Ridge, 5 folds plus full refit (per version) | 2 h | 4.2 GB |
| LightGBM, 10 models (per version) | 15 min | 1.8 GB |
| Chunked test prediction (per version) | 5 min | 1.2 GB |

Swap never grew during the full-data stages. Disk needed is 8 GB for the two cached
matrices.

### 4.2 Comparison with the historical submissions (372,812 test rows, all IDs matched)

| Version | Target | Pearson | MAE | RMSE | Max abs | Mean hist / rec | SD hist / rec |
|---|---|---:|---:|---:|---:|---|---|
| v4 | valence | 0.9933 | 0.0414 | 0.0472 | 0.236 | 0.5352 / 0.5746 | 0.1628 / 0.1437 |
| v4 | arousal | 0.9960 | 0.0090 | 0.0131 | 0.192 | 0.4966 / 0.4962 | 0.1472 / 0.1469 |
| v2 | valence | 0.9909 | 0.0102 | 0.0174 | 0.274 | 0.5757 / 0.5760 | 0.1276 / 0.1291 |
| v2 | arousal | 0.9802 | 0.0164 | 0.0271 | 0.342 | 0.4427 / 0.4467 | 0.1353 / 0.1332 |
| v3 | valence | 0.9916 | 0.0099 | 0.0166 | 0.218 | 0.5753 / 0.5760 | 0.1265 / 0.1285 |
| v3 | arousal | 0.9882 | 0.0106 | 0.0165 | 0.247 | 0.4738 / 0.4731 | 0.1064 / 0.1076 |

All exactly equal rows are clipped values: 3,077 and 313 for v4; 2,439 and 716 for v2; 2,523 and 13 for v3.

**v4 valence is systematically different.** The fit is historical ≈ −0.1115 + 1.1255 ×
reconstructed, with residual SD 0.019. The offset is uniform across all four parliaments
(−0.039 to −0.041) and all NRC-coverage bands. v4 arousal shows no such offset. LightGBM
with squared loss is affine-equivariant in its target, and the Phase 1 blend is affine
too. An affine map of the valence output alone is therefore what different valence
Phase 1 constants would produce: about anchor 0.52 and SD 0.14 instead of 0.5625 and
0.125. A post-hoc rescaling of the valence column would produce the same pattern.
Neither appears in any Git commit or branch.

**Phase 1 is exact.** It matches the earlier independent reconstruction for v2, v3 and v4.
For v2 it also matches the frozen historical Phase 1 cache exactly. All remaining
differences therefore arise in Phase 2.

## 5. Attribution of the remaining differences

Possible causes:

- **Environment, which cannot be removed without the teammates' setup:**
  - LightGBM version (4.7.0 here) and thread count (8 here, `n_jobs=-1`);
  - histogram-sum order;
  - scikit-learn `GroupKFold` assignment, which changed across releases;
  - NumPy `argsort` tie-breaking at the 50,000/25,000-feature vocabulary boundary;
  - BLAS and CPU architecture.
- **Configuration, for v4 valence only:** the systematic affine difference described in §4.2.

Sensitivity baseline on this machine (`src/experiments/lowmem_sensitivity.py`, v4 LightGBM stage
refitted on the cached v4 inputs):

- **Determinism (`n_jobs=-1`, the original setting):** the retrained models give a prediction CSV
  **byte-identical** to the main v4 reconstruction (Pearson 1.0, max difference 0.0). The whole
  reconstruction is therefore reproducible here, and the gaps from the historical files come from
  outside this environment.
- **Thread count (`n_jobs=4`):** the predictions change only slightly:

  | 4 vs 8 threads | Pearson | MAE | Max abs | Identical rows |
  |---|---:|---:|---:|---:|
  | Valence | 0.99999999 | 3.8e-7 | 0.002 | 372,701 / 372,812 |
  | Arousal | 0.99998 | 5.8e-4 | 0.016 | 1,297 / 372,812 |

  The historical gaps are 15–30× larger in MAE: arousal 0.009 for v4, 0.016 for v2 and
  0.011 for v3; valence 0.010 for v2 and v3. **Thread count alone does not explain them.**
  The remaining candidates cannot be separated without the teammates' environment and
  commands:
  - LightGBM version;
  - scikit-learn `GroupKFold` and `KFold` assignment across releases;
  - NumPy tie-breaking at the vocabulary boundary;
  - platform and BLAS;
  - configuration differences.

  For v4 valence, a configuration difference is the most likely cause, because its
  difference is systematic and affine (§4.2).

## 6. Status by pipeline

| Pipeline | Low-memory implementation equals original code | Full-data retraining | Historical predictions reproduced |
|---|---|---|---|
| v4 `team_sub04_combined` | Yes, bitwise (E1–E3) | Done | Arousal approximately; valence **no**, systematic difference |
| v2 `team_sub02_lgbm` | Yes, same components | Done | Approximately; no systematic bias |
| v3 `team_sub03_lgbm` | Yes, same components | Done | Approximately; no systematic bias |

External blocker: only the teammate who produced `team_sub04_combined.csv` can say which
valence configuration or post-processing was used. With that, a revised v4 run reuses the
cached TF-IDF matrices and needs about 2.5 h on this laptop.

These retrained models do not change the eligibility position. The historical score-based
stack (`sub_06`/`sub_12`) remains blocked pending an organizer ruling.

## 7. Artifacts

Models, one directory per version under `models/reconstructed/lowmem/<name>/`:

```text
metadata.json
unsupervised_va.joblib
tfidf_ridge.joblib
lgbm_valence_chunks_weighted_mean.joblib
lgbm_arousal_chunks_weighted_mean.joblib
comparison.json
```

Other files:

- **Predictions:** `submissions/reconstructed/<name>_lowmem.csv`.
- **Shared TF-IDF cache:** `models/reconstructed/lowmem/work/shared/`. It holds the
  vectorizers, X, √w-rescaled X and pass-1 counts, about 8.3 GB, and can be deleted and
  rebuilt with the `tfidf` stage.
- **Logs, watchdog and runner scripts:** `models/reconstructed/lowmem/logs/`.
- **Code:**
  - `src/experiments/reconstruct_lgbm_lowmem.py`, the stages and the equivalence tests;
  - `src/experiments/lowmem_sensitivity.py`, the environment baseline.

Commands, run from the repository root; each stage is cached and resumable:

```bash
python3 -m src.experiments.reconstruct_lgbm_lowmem equivalence
for s in prep tfidf ridge lgbm predict compare; do
  python3 -m src.experiments.reconstruct_lgbm_lowmem $s --version v4    # or v2, v3
done
python3 -m src.experiments.lowmem_sensitivity --n-jobs -1    # determinism
python3 -m src.experiments.lowmem_sensitivity --n-jobs 4     # thread sensitivity
# fitted bundle → existing historical inference CLI (for v2/v3 the stage binds that commit's Phase 1)
python3 -m src.modeling.predict --input data/samples/sample_x_test.csv \
    --output submissions/live/v4_lowmem_sample.csv --models-dir models/reconstructed/lowmem/team_sub04_combined
```

No historical artifact, official submission, Semantic Student C file or Task 2 file was
modified.
