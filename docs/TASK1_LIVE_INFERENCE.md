# Task 1 — Live inference pipeline (final)

Date: 2026-11-29 · Branch: `senghak`

## 1. Decision

The model ready for the live code assessment is **Semantic Student C**. It is the
only historical Task 1 pipeline whose fitted model has been fully recovered and
verified. Valence uses candidate D, the equal blend of theory proxy B and the
semantic student. Arousal uses candidate C, the semantic student alone.

| | Valence | Arousal |
|---|---|---|
| Interim leaderboard CCC of this exact model (`sub_04_semantic.csv`) | 0.28 | 0.21 |
| Historical final submission (`sub_12`), for comparison only | 0.36 | 0.59 |

The live model does **not** reproduce the final 0.36 / 0.59 submission, for two
reasons:

- The final valence column comes from the teammate pipeline
  `team_sub04_combined`, and its fitted LightGBM files are missing.
- The final arousal column is a stack whose weights were derived from
  leaderboard scores. It stays blocked until the organizers clarify whether
  this is allowed. It would also need the missing LightGBM v2 and v3 bundles.

## 2. What was implemented

There is one new entrypoint, `src/modeling/predict_semantic.py`, which loads the
recovered bundle:

```text
models/reconstructed/semantic_student_C/semantic_student.joblib     # hashed TF-IDF + GloVe scaler + Ridge
models/reconstructed/semantic_student_C/theory_proxies.joblib       # rank-normal theory proxies B (fitted on train)
models/reconstructed/semantic_student_C/inference_calibration.json  # frozen calibration constants (new)
```

The historical code computed every calibration statistic on the batch being
predicted: z-scoring of B, C and D, ±4 SD winsorization, and rescaling to the
`team_sub03_lgbm` mean and SD. As a result, a speech's score depended on which
other speeches were in the file.

The new entrypoint freezes all of these statistics once, computed on the
unlabeled full competition test batch that produced the historical file. It
stores them in `inference_calibration.json`, together with the SHA-256 of both
model files, and checks those hashes at load time. Prediction is now a fixed
row-by-row function that uses the same arithmetic order as the historical code.

No model was retrained or retuned, no leaderboard score is used, and no target
information is used. The reference moments, mean 0.5753 / SD 0.1265 for valence
and 0.4738 / 0.1064 for arousal, are fixed constants taken from the
`team_sub03_lgbm` prediction file, as in the historical pipeline.

Required input columns: `id`, `source`, `clean_text`, the 11 proxy features
listed in `src/experiments/proxies.PROXY_FEATURES`, and `glove_mean_00` to
`glove_mean_49`. Extra columns are ignored. The input may be CSV, Parquet or
XLSX. The output CSV has the columns `id`, `valence_chunks_weighted_mean` and
`arousal_chunks_weighted_mean`, in input row order.

## 3. Execution commands

Run all commands from the repository root.

```bash
pip install -r requirements-task1-inference.txt     # pinned, see §6

# Live assessment: any file with the input columns
python3 -m src.modeling.predict_semantic predict \
    --input data/samples/sample_x_test.csv \
    --output submissions/live/semantic_C_sample_predictions.csv
# add --overwrite to replace an existing output file

# Full verification: needs data/parquet/x_test_final.parquet and the historical CSVs
python3 -m src.modeling.predict_semantic check
```

`freeze` was run once, and it refuses to overwrite the existing file.
`src/experiments/reconstruct_semantic.py` refits the bundle from scratch in
about 5 minutes with a peak of 3.5 GB. It refuses to overwrite the existing
bundle.

Only `predict` is needed in the live assessment. It requires the three files
listed in §2 plus the input file. Models are not in Git (`models/*` is
gitignored under Art. 7 bis), so these three files, about 11 MB in total, must
be copied to the assessment machine.

## 4. Validation results

The full results are in
`models/reconstructed/semantic_student_C/inference_validation.json`.

| Check | Result |
|---|---|
| Full test (372,812 rows) replayed with frozen constants vs historical `sub_04_semantic.csv` | **byte-identical CSV** (SHA-256 `eb8585bb…8678`); IDs in identical order |
| Fresh student output on test vs the raw predictions saved at reconstruction | `np.array_equal` = True |
| 10,000-row sample: rows, ID order equal to input | 10,000; True |
| All predictions finite and within [0.02, 0.98] | True |
| Repeated run | identical |
| Batch invariance: shuffled sample split into 7 uneven chunks | max abs difference 0.0 |
| Batch invariance: 100 single-row calls | max abs difference 0.0 |
| XLSX copy of the sample vs CSV | identical predictions |
| Preserved historical artifacts (`docs/TASK1_PRESERVED_ARTIFACTS.sha256`, `models/reconstructed/SHA256SUMS`) | all checksums OK |

Predictions on the 10,000-row sample:

| | Mean | SD | Min | Max |
|---|---:|---:|---:|---:|
| Valence | 0.569 | 0.128 | 0.068 | 0.980 |
| Arousal | 0.475 | 0.107 | 0.132 | 0.903 |

Mean prediction by parliament:

| | Assemblée | Sénat | UK Commons | US Congress |
|---|---:|---:|---:|---:|
| Valence | 0.542 | 0.520 | 0.606 | 0.608 |
| Arousal | 0.463 | 0.443 | 0.488 | 0.507 |

The sample comes with all-zero target templates only, so these checks cover
validity and reproducibility, not accuracy. All sample IDs are training IDs, and
3,483 of the 10,000 rows were in the student's 300,000-row training sample.

### Runtime and memory

Measured on a MacBook Air M-series with 8 GB of RAM, using `/usr/bin/time -l`.

| Command | Wall time | Max RSS | Peak footprint |
|---|---:|---:|---:|
| `predict` on the 10k CSV (end to end, including imports and loading) | 3.3 s (0.7 s inside the script) | 0.38 GB | 0.25 GB |
| `predict` on the 10k XLSX | 12.7 s (mostly Excel parsing) | — | 0.34 GB |
| `check` (full test replay + all sample checks) | 22.7 s | 1.22 GB | 1.26 GB |

## 5. Historical reconstruction: final status

> Update: the LightGBM v2/v3/v4 bundles were subsequently retrained locally (approximate, not
> exact reproductions; v4 valence differs systematically). See `docs/TASK1_LOWMEM_RECONSTRUCTION.md`.
> Semantic Student C remains the verified live-assessment model.

| Pipeline | Status | Blocker |
|---|---|---|
| Semantic Student C | **Reproduced byte-for-byte; live pointwise inference verified** | — |
| `team_sub04_combined` (v4, LB 0.36 V / 0.45 A) | Phase 1 rebuilt; Ridge and LightGBM bundle missing | **External**: teammate's fitted files (`metadata.json`, `tfidf_ridge.joblib`, `lgbm_*.joblib`), or an authorized machine with much more RAM |
| `team_sub02_lgbm` (v2) | Phase 1 reproduced exactly; Phase 2 missing | Same as v4 |
| `team_sub03_lgbm` (v3) | Phase 1 rebuilt; Phase 2 missing | Same as v4 |
| Final arousal stack (`sub_06`) | Not implemented | **Organizer ruling** on leaderboard-score stacking, plus the v2 and v3 bundles |

Recovery search, 2026-11-29:

- No `tfidf_ridge`, `lgbm_*` or other fitted LightGBM artifact exists in any Git
  commit or branch, local or remote.
- None exists on this disk either. The only match is
  `~/Downloads/sub_04_combined.csv`, which is a prediction file identical to
  `submissions/reference/team_sub04_combined.csv`.

Reconstructing these bundles on this machine was judged disproportionate, for
four reasons:

1. The unchanged training run thrashes swap at the 75,000-feature TF-IDF stage
   on 681,058 rows (see `TASK1_RECONSTRUCTION_REPORT.md`).
2. A memory-engineered equivalent would require disk-spilled n-gram counting.
   It would also have to replicate scikit-learn's vocabulary tie-breaking
   exactly, then train ten LightGBM models of 1,500 trees.
3. Even then, equality with the teammate's file could not be guaranteed, because
   the historical LightGBM version, thread count and command line are unknown.
4. The deadline does not allow it.

If the teammate supplies the v4 bundle, put it in a **new** directory, for
example `models/recovered/team_sub04_combined/`. Then run:

```bash
python3 -m src.modeling.predict --input data/parquet/x_test_final.parquet \
    --output submissions/recovered/team_sub04_combined_replay.csv \
    --models-dir models/recovered/team_sub04_combined
```

Compare the output with `submissions/reference/team_sub04_combined.csv` before
any use. Its inference path uses saved training statistics only, so it is
pointwise. Only after an exact replay should it replace Semantic C as the live
model, as a single non-stacked pipeline.

## 6. Limitations

- **Transductive calibration.** The frozen constants were computed on the
  unlabeled features of the competition test set, as the historical pipeline
  did implicitly. They are affine, apart from winsorization at ±4 SD and the
  output clip. They change the mean and spread of the predictions, but not
  their ranking.
- **Inherited reference moments.** The target moments come from another model's
  prediction file (`team_sub03_lgbm`), not from data. Under CCC, calibration
  alone moved interim scores by about 0.02 (EXPERIMENTS §9).
- **Known design weakness.** The default TF-IDF tokenizer drops punctuation, so
  the student loses the exclamation signal that the leaderboard rewarded on
  arousal (EXPERIMENTS §7d). It was not fixed, because fixing it would make a
  different model.
- **No ground truth.** The student is trained on label-free theory proxies.
  Out-of-fold fidelity to those proxies is 0.84–0.90 for valence and 0.79–0.85
  for arousal across folds. This measures fidelity, not accuracy.
- **Version sensitivity.** The joblib pickles were verified only with the pinned
  environment: Python 3.12.6, numpy 2.4.4, pandas 2.3.3, scikit-learn 1.9.0,
  scipy 1.17.1 and joblib 1.5.3.
- **Untested sources.** Speeches from a source other than the four training
  parliaments (for example `italia`) fall back to a pooled rank reference for
  the within-parliament exclamation construct. This was not validated.

## 7. Methodology and results summary (for the paper)

> **Task 1 model.** Because no training labels were provided, we built
> label-free proxy targets and trained a supervised "student" to generalize
> them. For each dimension, the theory proxy (B) is an equal-weight composite
> of rank-normalized constructs fitted on all 869,896 training speeches.
> Valence combines negation-corrected NRC valence, crisis framing and social
> tone. Arousal combines NRC arousal, the share of high-arousal words and
> exclamation density ranked within each parliament. A multi-output Ridge
> regression (α = 1) then learns these proxies from inputs the proxies do not
> use. These are word 1–2-gram hashed TF-IDF features in the original language
> (2^20 dimensions) and the 50 supplied GloVe dimensions. Training uses
> 300,000 speeches, stratified by parliament, weighted by lexicon reliability
> and grouped by identical text in five-fold cross-validation. The student
> reproduces the proxies out of fold with r = 0.84–0.90 for valence and
> 0.79–0.85 for arousal. Final scores are the B + C blend for valence and C for
> arousal, winsorized at ±4 SD and mapped to fixed reference moments.
>
> **Reproducibility.** The model was re-fitted from the archived commit, and
> its test predictions are byte-identical to the submitted file (interim CCC
> 0.28 valence, 0.21 arousal). For deployment, every batch-dependent statistic
> was frozen into constants, which makes inference row-wise and
> batch-invariant (difference 0.0 across chunkings and single-row calls). On
> 10,000 speeches, inference takes 3.3 s with 0.4 GB of memory on an 8 GB
> laptop.
>
> **Disclosure.** Our best interim scores (0.36 / 0.59) came from a teammate
> LightGBM pipeline, whose fitted files could not be recovered, and from a
> stack weighted by leaderboard scores. We do not deploy either, pending model
> recovery and an organizer ruling.

## 8. Files

Created:

- `src/modeling/predict_semantic.py`
- `requirements-task1-inference.txt`
- `docs/TASK1_LIVE_INFERENCE.md`
- `models/reconstructed/semantic_student_C/inference_calibration.json` (gitignored)
- `models/reconstructed/semantic_student_C/inference_validation.json` (gitignored)
- `submissions/live/semantic_C_sample_predictions.csv` (gitignored)

Modified:

- `README.md`: the Task 1 live-inference lines.
- `models/reconstructed/SHA256SUMS`: one line appended, the calibration file hash.
- `docs/TASK1_RECONSTRUCTION_REPORT.md`: a pointer to this file.

Unchanged: all historical models, predictions, caches, the official
submission, and all Task 2 code, notebooks, website and figures.
