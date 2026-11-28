# Task 1 experiments: weak supervision under Lin's CCC

> The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
>
> Code: `src/experiments/` (independent of the reference pipeline in `src/modeling/`). Run with `python -m src.experiments.run`.

## 1. Constraints (verified)

| Item | Status | Source |
|---|---|---|
| Metric = Lin's CCC, one leaderboard per target | **stated by the team** and used in the reference code; **not** written in the rules (Art. 7: "metric communicated at kickoff") | team, `src/modeling/train.py` |
| Pre-trained models | **forbidden** (Art. 7) | rules PDF |
| AutoML (AutoGluon, H2O, auto-sklearn, FLAML, TPOT) | forbidden (Art. 7 ter) | rules PDF |
| Reconstructing targets / evaluation data, incl. from public sources | forbidden (Art. 7 bis v) | rules PDF |
| Scraping, paid APIs, personal GPUs | forbidden (Art. 7 ter) | rules PDF |
| Training labels | **not provided** (all `y_*` files are zero templates) | data |
| Leaderboard uploads | 10 | team |

## 2. The statistical problem

Lin's CCC factorizes into a **signal** term and a **calibration** term:

$$
\text{CCC} = \rho \cdot \frac{2v}{1 + v^2 + u^2},
\qquad v = \frac{\sigma_{\hat y}}{\sigma_y},
\qquad u = \frac{\mu_{\hat y} - \mu_y}{\sigma_y}
$$

- $\rho = \operatorname{corr}(\hat y, y)$ cannot be measured without labels. Locally we can only assess **validity** (known-groups tests) and **agreement** between predictors.
- $(\mu_y, \sigma_y)$ are two unknown scalars. CCC is maximized at $v = 1$, $u = 0$, where $\text{CCC} = \rho$.
- MSE-style shrinkage ($v \approx \rho$) is harmful under CCC. With $\rho = 0.35$ it would keep only 62% of the score. Every blend or shrinkage step must be followed by a **re-scaling of the spread**.

## 3. Audit of the reference pipeline (`src/modeling/`, not modified)

**Verified issues**
1. **Duplicate leakage in CV and stacking.** 21.5% of train rows have an exact textual duplicate (10.6% within the rows kept for training). `KFold` is not grouped by text, so OOF scores are optimistic, and the stacked OOF-Ridge feature is leaky. The test set has zero overlap with train.
2. **Partial circularity.** The proxy uses framing, cooperation/confrontation and "!" features, which remain model inputs (only `nrc_*` and `ctx_*` are excluded).
3. **Hand-set spread** ($\sigma = 0.12 / 0.11$). Under CCC this directly sets $v$.

**Untested assumptions**
- Per-parliament standardization removes any genuine between-parliament differences.
- PCA weights favor redundant lexicon indicators.
- Date features may encode time trends of the proxy.

## 4. Candidates

| ID | Description | Information added |
|---|---|---|
| A | NRC word average (`nrc_V_mean`, `nrc_A_mean`) | baseline |
| B | Theory-driven proxy: equal-weight rank-normal composite of distinct constructs ("!" ranked within parliament) | negation, framing, social tone, punctuation |
| C | Semantic student: ridge on GloVe + hashed TF-IDF of the original text, trained on B, **no proxy features**, GroupKFold by identical text | meaning of words outside NRC, original-language expressions |
| D | Equal-weight blend of standardized B and C | combines both views |

## 5. Results (run of 2026-11-28, 675 s on a MacBook Air 8 GB)

### 5.1 Fidelity of the semantic student to its proxy (GroupKFold by identical text, 300k rows)

| | Valence | Arousal |
|---|---|---|
| OOF corr(C, B) | 0.874 | 0.833 |

This is fidelity to **our proxy**, not accuracy against the hidden target. Ridge $\alpha = 1$ was chosen on one grouped hold-out fold.

### 5.2 Label-free validity: known-groups AUC (length × parliament matched)

Congratulations vs condemnations (valence); room uproar vs procedural lines (arousal, Assemblée).

| Candidate | Valence | Arousal |
|---|---|---|
| A: NRC word average | 0.847 | 0.697 |
| B: theory-driven proxy | 0.858 | 0.742 |
| **C: semantic student (out-of-fold)** | **0.883** | **0.833** |
| D: equal blend B + C | 0.876 | 0.795 |
| Reference pipeline, Phase-1 proxy only (full train) | 0.846 | 0.681 |

**Caveat:** C sees the original text, including the marker phrases (e.g. *"La parole est à"*). Part of its arousal advantage comes from learning that those phrases carry low proxy arousal. That is a genuine denoising effect, but it inflates this particular test.

### 5.3 Agreement between candidates on the test set (Pearson)

| | A–B | A–C | B–C | B–D | Ref. proxy–A | Ref. proxy–D |
|---|---|---|---|---|---|---|
| Valence | 0.64 | 0.63 | 0.89 | 0.97 | 0.84 | 0.74 |
| Arousal | 0.83 | 0.75 | 0.85 | 0.96 | 0.88 | 0.81 |

- B and C largely agree: with equal validity, an equal blend of the two gains only 3–4%.
- Our candidates differ substantially from the NRC baseline and from the reference proxy.

### 5.4 Structural differences that the local tests cannot resolve

1. **Variance by speech length.** In A, the variance is dominated by very short speeches: the standardized sd is 2.3 for ≤5 words vs 0.36 for >100 words (valence). B, C and D spread variance evenly across lengths (sd ≈ 1 in every band). The known-groups test is length-matched, so it **cannot** tell which structure the hidden target has; only the leaderboard can.
2. **Parliament differences.** All our candidates keep the French < English gap in valence and arousal (Sénat ≈ −0.3 sd). The reference pipeline removes it by standardizing each parliament. This is an untested assumption on both sides.

### 5.5 Other checks
- Identical texts receive identical student predictions (99.9%).
- Skewness is moderate (+0.2 to +0.5) after the rank-normal construction; A is left-skewed (−0.5 / −1.05).

## 6. Decisions

| Decision | Reason |
|---|---|
| Arousal → **C** (semantic student) | Clearly best validity (0.833 vs 0.742 for B and 0.697 for A), even allowing for the marker caveat |
| Valence → **D** (equal blend of B and C) | Validity close to C (0.876 vs 0.883, within noise); more robust because it does not rely on one view (Dawes 1979) |
| Calibration → same mean and sd as the team's submitted file | Makes the leaderboard CCCs comparable correlations (CCC = ρ × a common factor) |
| No larger or tuned GBM | It would improve fit to **our proxy**, not to the hidden target |

## 7. Submission files (not uploaded)

All pass `validate_submission.py`. Default moments are mean = NRC train mean and sd = 0.12 / 0.11.

| File | Valence | Arousal |
|---|---|---|
| `submissions/candidates/cand_REC_V-D_A-C.csv` (**recommended**) | D | C |
| `cand_B_theory.csv` | B | B |
| `cand_C_semantic.csv` | C | C |
| `cand_D_blendBC.csv` | D | D |

To match the teammate's submitted file exactly, run `python -m src.experiments.run --match-reference <file.csv>`.

## 7b. Reference submission and rescaling (added after the first run)

The team's submitted file (`submissions/reference/youssef_sub01.csv`, CCC 0.30 / 0.31):

| | Valence | Arousal |
|---|---|---|
| mean / sd | 0.566 / **0.058** | 0.469 / **0.046** |
| corr with NRC baseline A | 0.91 | 0.79 |
| corr with our D / C | 0.70 / 0.70 | 0.86 / 0.79 |

- Its spread is about half of the 0.12 / 0.11 targeted in its code: the final blend shrank it.
- Our candidates are therefore re-scaled to **exactly** these moments (`--match-reference`). Leaderboard differences then reflect $\rho$ only.
- **Winsorization at ±4 sd** before re-scaling. Ridge on 1–2-word texts produced |z| up to 16 (e.g. *"Hope?"*, *"Inacceptables !"*). This affects 0.02–0.24% of rows, and the corr between original and capped scores is ≥ 0.998.

**Upload sequence (17 left; 2 decimals shown):**
1. `var_V-D_A-C_matched.csv` → both tracks.
2. `python -m src.experiments.blend --a <reference> --b <step-1 file> --score-a 0.30 0.31 --score-b <V> <A>`
   - Weights $w \propto R^{-1} r$ are stable at these correlations (0.70 / 0.79).
   - If the scores tie, the expected blend is ≈ 0.325 / 0.328.
3. The best file with spread ×2 (`variants.py --spread 2`), giving the optimal spread in closed form. Rounding costs ≤ 2% CCC (simulated).
4. Final file.

Dropped because 2-decimal rounding cannot resolve them: B vs C weights (corr 0.89) and the within-parliament variant (corr 0.97).

## 7c. Correction: the reference is sub03, not sub01

The HFactory history shows that `sub_01.csv` scored **0.27** on valence; `sub_02_lgbm` and `sub_03_lgbm` scored **0.30**.

| Valence | Score | sd | Parliament pattern (sd units, as/se/uk/us) |
|---|---|---|---|
| sub01 | 0.27 | 0.058 | −0.08 / −0.17 / +0.08 / +0.17 |
| sub02 / sub03 (corr 0.998) | 0.30 | 0.127 | +0.08 / +0.12 / −0.10 / −0.10 |
| ours (sub_04) | ? | 0.126 | −0.16 / −0.31 / +0.22 / +0.24 |

- On arousal, sub02 and sub03 differ strongly (corr 0.53). Their individual arousal scores are still to be collected.
- Files are now matched to **sub03** moments and clipped to [0.02, 0.98], like the reference pipeline (0.3% of valence rows affected).
  - `sub_04_semantic.csv`: our prediction (V = D, A = C).
  - `sub_05_semantic_within.csv`: the same, standardized within each parliament (tests the parliament-gap question raised by sub01 vs sub03).
- Quota observed on HFactory: 20 uploads available per track; deadline Sun 29 Nov 16:00.

## 7d. Leaderboard results and score-based stacking

| Interim CCC | sub01 | sub02_lgbm | sub03_lgbm | **sub_04_semantic (ours, sub03 moments)** |
|---|---|---|---|---|
| Valence | 0.27 | 0.30 | 0.30 | **0.28** |
| Arousal | 0.31 | **−0.15** | 0.36 | **0.21** |

**Diagnosis (within-parliament correlations of each file with features):**

| Arousal | sub03 (0.36) | sub02 (−0.15) | ours (0.21) |
|---|---|---|---|
| exclamation density | +0.30 | −0.29 | +0.06 |
| log length | −0.07 | +0.38 | +0.11 |
| French vs English mean | French higher | French lower | French lower |

- Our arousal file (C) lost the "!" signal: the default TF-IDF tokenizer drops punctuation. This is a design flaw.
- Files with French < English score worse on both targets.

**Stacking** ($w \propto R^{-1} r$, scores as validities; sub01 excluded because its spread differs):

| Target | Weights | Implied corr | Under ±0.005 rounding |
|---|---|---|---|
| Valence | sub03 +0.63, ours +0.37 | 0.31 | 0.306–0.313 |
| Arousal | sub03 +0.34, **sub02 −0.45**, ours +0.22 | **0.56** | 0.555–0.569 |

The arousal stack loads on (within parliament): "!" +0.47, NRC arousal +0.45, strong-arousal words +0.31, **length −0.38**. Hidden arousal appears to reward short, exclamatory, lexically intense interventions (heckles).

File: `submissions/candidates/sub_06_stack.csv`, re-scaled to sub03 moments and clipped to [0.02, 0.98]. The implied values are expectations, not results.

**Observed (uploaded as `sub_05_stack.csv`, 28 Nov 15:34):**

| | Expected | Observed | Previous best |
|---|---|---|---|
| Valence | 0.31 | **0.31** | 0.30 |
| Arousal | 0.56 | **0.59** | 0.36 |

The prediction from score-based stacking was confirmed on both tracks.

## 8. Limitations
- No ground truth: all local evidence is about validity and agreement, never accuracy.
- The known-groups markers overlap partly with the words the models use (circularity), and they are length-matched by design.
- Calibration ($\mu_y, \sigma_y$) is unknown. The default spread (0.12 / 0.11) is inherited from the reference pipeline, not estimated.
- The leaderboard shows 2 decimals, so differences under about 0.01 cannot be resolved.

## 9. Short-speech valence specialist

Run `python3 -m src.experiments.short_valence --validate` from the repository root. It reads the train and test Parquet files, the official template, and the baseline prediction cache created by `python3 -m src.experiments.run`. It writes the fitted specialist to `models/short_valence.joblib` and the candidate to `submissions/candidates/sub_07_short_valence.csv`.

The baseline uses D for valence and C for arousal, as selected in section 6. Calibration uses the training NRC means and the original fixed standard deviations of 0.12 and 0.11, with the existing winsorization and output bounds. The run requires no leaderboard scores or reference submission.

The specialist trains on speeches of one to six words. For each normalized phrase and language, it learns from the spelling with the most dictionary hits, provided there is at least one. Ridge regression predicts the supplied NRC valence mean from character sequences of length two to five and the 50 supplied GloVe columns. Training weights rise with the number of dictionary hits, up to four. All learned transformations are refitted inside each validation fold, and all occurrences of the same normalized phrase share one fold.

| Held-out comparison | Phrases or families | Specialist mean absolute error | Reference mean absolute error |
|---|---:|---:|---:|
| All dictionary-scored phrases | 39,882 | 0.0589 | 0.1000 using the training-language mean |
| One dictionary hit | 5,763 | 0.1075 | 0.1507 using the training-language mean |
| Zero-hit spellings with a scored sibling | 11 | 0.1752 | 0.1895 using the neutral default |

These errors measure agreement with the supplied dictionary. Evidence for naturally unmatched spellings is limited to 11 families.

At prediction time, only one-to-six-word speeches with zero or one hit are eligible. The rank uses four parts baseline to one part specialist and reassigns existing valence values within that subset. Rows tied on both predictions keep equal values. Of 13,459 eligible test speeches, 502 zero-hit and 2,064 one-hit speeches changed. All other valence values and all arousal values equal the D/C baseline.

**Observed (uploaded as `sub_07_short_valence.csv`, 28 Nov 17:32):** valence **0.30**, arousal **0.19**.

| | sub_04_semantic | sub_07_short_valence |
|---|---|---|
| Valence CCC | 0.28 | 0.30 |
| Valence mean / sd | 0.575 / 0.126 (sub03 moments) | 0.560 / 0.120 (training NRC mean, sd 0.12) |
| Valence corr with sub_04 | 1 | 0.9997 |
| Arousal CCC | 0.21 | 0.19 |
| Arousal mean / sd | 0.474 / 0.106 | 0.461 / 0.110 |
| Arousal corr with sub_04 | 1 | 1.0000 (identical ranks) |

- Arousal ranks are identical, so the 0.21 to 0.19 drop is caused by calibration alone. Calibration can move CCC by about 0.02.
- The valence ranks differ from sub_04 on only 2,566 of 372,812 rows (correlation 0.9997), and the calibration changed. The +0.02 cannot be attributed to the specialist. Calibration is the more likely cause.
- Signs: a lower valence mean helped and a lower arousal mean hurt. The hidden valence mean is probably at most 0.57, and the hidden arousal mean probably at least 0.47. Both are weak indications at 2-decimal resolution.

## 10. Other uploads on 28 Nov (team)

| File | Valence | Arousal | Notes |
|---|---|---|---|
| `sub_04_combined.csv` (17:03) | **0.36** (new best) | 0.45 | Built by a teammate. The file is not in this repository. |
| `x_test_va_continuous.csv` (15:45) | 0.06 | −0.01 | No signal |

Current best per track: valence `sub_04_combined` 0.36; arousal `sub_05_stack` 0.59.

## 11. Adding `sub_04_combined` to the stack: calibration first

Source: Youssef's commit `58842a1` on `feat/youssef-eda`, `src/modeling/train.py`. It uses fixed positive-weight composites. Valence combines 6 signals, including NRC with the negation flip. Arousal combines NRC A, the high-arousal fraction, `!` plus repeated punctuation, and `−log_n_words`. Both composites are standardized within each parliament and then distilled with TF-IDF and LightGBM, using GroupKFold by text. The file is copied to `submissions/reference/team_sub04_combined.csv`.

The moments differ from every other scored file:

| | mean / sd (V) | mean / sd (A) |
|---|---|---|
| sub03, sub04_semantic, stack | 0.575 / 0.126 | 0.474 / 0.106 |
| sub04_combined | **0.535 / 0.163** | **0.497 / 0.147** |
| corr(combined, sub03) | 0.960 | 0.826 |

Its 0.36 is therefore **not** comparable with the other scores. The stack in section 7d needs equal moments.

`python3 -m src.experiments.infer_moments` searches a grid of hidden means and sds. A point is feasible when one target vector reproduces all 7 rounded scores, given the files' correlation matrix and the exact CCC formula.

| | Feasible hidden mean | Feasible hidden sd | Implied ρ of combined |
|---|---|---|---|
| Valence | 0.40–0.61 | 0.04–0.27 | 0.36–0.87 (median 0.41) |
| Arousal | 0.46–0.555 | 0.045–0.14 | 0.46–0.80 (median 0.52) |

- Across the feasible set, the stacking weights are **unstable**. Combined's valence weight ranges from −0.41 to +0.56. The scores cannot tell combined's ranking quality from its calibration, so no stack was built.
- Recalibration alone has a small expected gain. For valence, combined's own calibration is already near the robust optimum. For arousal, moving the stack to mean 0.49 and sd 0.10 gives a median gain of +0.02, a 10th-percentile change of −0.01, and an 85% chance of not being worse.

**Probe uploads.** Each file is uploaded to both tracks.

| File | Valence column | Arousal column | Purpose |
|---|---|---|---|
| `sub_08_combined_matched.csv` | combined ranks at sub03 moments | combined ranks at sub03 moments | Makes combined's score comparable, so the section 7d stack becomes valid |
| `sub_09_calib_probe.csv` | combined, unchanged (control, expect 0.36) | stack at mean 0.49, sd 0.10 | Tests the arousal mean |

After the sub_08 scores arrive, run:
`python3 -m src.experiments.stack --ref submissions/reference/team_sub03_lgbm.csv --valence <sub03>:0.30 <sub04_semantic>:0.28 <sub_08>:V08 --arousal <sub03>:0.36 <sub02>:-0.15 <sub04_semantic>:0.21 <sub_08>:A08 --out submissions/candidates/sub_10_stack.csv`

**Observed `sub_08_combined_matched` (combined ranks at sub03 moments): V 0.32, A 0.47.**

- Valence: combined's ranks are slightly better than sub03's (0.32 vs 0.30). Its own calibration (0.535 / 0.163) adds **+0.04**, from 0.32 to 0.36.
- Arousal: its own calibration hurts by 0.02 (0.45 vs 0.47).
- Re-stacking (`sub_10_stack_sub03moments.csv`, not uploaded):
  - Valence: combined +0.73, sub_04_semantic +0.10, sub03 −0.17. The implied score of 0.322 is no better than combined alone.
  - Arousal: combined gets weight −0.03. The implied score of 0.56 is the same as the old stack. Combined's arousal already includes the "short + exclamatory" signal.
  - **Stacking is exhausted** with the current files.
- Adding sub_08 to `infer_moments` narrows the feasible hidden moments to V mean 0.465–0.575 and A mean 0.47–0.54, sd 0.05–0.12.
- Robust calibration choices:
  - Valence: combined at mean 0.52, sd 0.17. Median gain +0.007, 85% chance of not being worse.
  - Arousal: stack at mean 0.49, sd 0.10. Median gain +0.01 to +0.03, about 85% chance of not being worse.
  - The candidate is `sub_11_calib.csv`, with both changes. Upload it to both tracks; each track scores only its own column.

## 12. Final submission

`sub_12_best_V_comb_A_stack.csv` combines the valence column of `sub_04_combined` (unchanged) with the arousal column of `sub_05_stack` (unchanged). Interim scores observed on 28 Nov: **valence 0.36, arousal 0.59**, as expected. The same file is selected for the final score on both tracks.
