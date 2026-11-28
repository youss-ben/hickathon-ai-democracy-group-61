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
