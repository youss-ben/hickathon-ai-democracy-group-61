# Method: weakly supervised estimation of valence and arousal

## Notation

| Symbol | Meaning |
|---|---|
| $i$ | a speech |
| $\mathcal{I}_{tr},\ \mathcal{I}_{te}$ | training speeches (`x_train_final`, 870k) and test speeches (`x_test_final`, 373k) |
| $x_i \in \mathbb{R}^{p}$ | feature vector of speech $i$ ($p = 214$) |
| $s(i)$ | parliament of speech $i$ |
| $n_i,\ h_i$ | number of words, number of lexicon (NRC) words in speech $i$ |
| $c \in \{V, A\}$ | target: valence or arousal |
| $y_i^{c}$ | **true** target: hidden, known only to the organisers |
| $\tilde{y}_i^{c}$ | **proxy target**, built by us |
| $\hat{y}_i^{c}$ | **model prediction** |

## 1. Rules

For each target $c$, define $K_c$ simple scoring rules

$$
r_k^{c}(x_i), \qquad k = 1, \dots, K_c
$$

Examples: the NRC word average, a negation correction, the strong-positive minus strong-negative word share, `!` density, intensifier density.

## 2. Normalisation

Put each rule on a common scale with empirical percentiles:

$$
z_{ik} = F_k\big(r_k(x_i)\big) - \tfrac{1}{2}
$$

$F_k$ is the empirical cumulative distribution function of rule $k$:

- **pooled over all parliaments** for content rules (lexicon, framing);
- **within parliament $s(i)$** for transcription-dependent rules (punctuation), because French and UK/US transcripts mark "!" differently.

## 3. Aggregation

$$
\hat{s}_i^{c} = \sum_{k=1}^{K_c} w_k^{c}\, z_{ik}
$$

The weights $w^{c}$ are either:

- **(a)** the first principal component of $\{z_{ik}\}$, with its sign chosen so that $\operatorname{corr}(\hat{s}^{c}, r_1^{c}) > 0$; or
- **(b)** set by hand from theory.

## 4. Reliability shrinkage → proxy target

$$
\lambda_i = \frac{h_i}{h_i + \kappa},
\qquad
\tilde{y}_i^{c} = \lambda_i\, \hat{s}_i^{c} + (1 - \lambda_i)\, \bar{s}^{c}_{s(i)}
$$

- $\bar{s}^{c}_{s}$ is the mean score in parliament $s$.
- $\kappa > 0$ sets how strongly speeches with few lexicon words are pulled toward that mean.
- For video placeholders, $\tilde{y}_i^{c} = \bar{s}^{c}_{s(i)}$.

## 5. Model

$$
\hat{\theta} = \arg\min_{\theta} \sum_{i \in \mathcal{I}_{tr}} \big(\tilde{y}_i^{c} - f_{\theta}(x_i)\big)^2,
\qquad f_{\theta} = \text{LightGBM}
$$

It is checked with $K$-fold cross-validation, using $\rho\big(f_{\hat{\theta}}(x_i),\ \tilde{y}_i^{c}\big)$ on held-out folds.
**This measures how faithfully the model reproduces the proxy, not whether it is correct.**

## 6. Prediction and evaluation

$$
\hat{y}_i^{c} = f_{\hat{\theta}}(x_i), \qquad i \in \mathcal{I}_{te}
$$

The predictions are written into `y_test_zero.csv`. The leaderboard returns

$$
M\big(\hat{y}^{c},\ y^{c}\big)
$$

on a hidden interim subset of $\mathcal{I}_{te}$. The metric $M$ is unknown (probably a correlation). The final ranking uses a different hidden subset.

**Model selection:** among candidate versions $m = 1, \dots, m_{\max}$ (different rules, weights or $\kappa$), keep the $m$ with the best $M$, using about one upload per candidate.

## 7. Live assessment

The same $f_{\hat{\theta}}$ is applied to `sample_x_test` (10k training speeches) to show that the pipeline runs. It is not scored.

## Approach in one line

Since $y$ is unobserved, we build a weakly supervised proxy $\tilde{y} = g(x)$ (steps 1–4), learn $f \approx \tilde{y}$ (step 5), and use the leaderboard $M(\hat{y}, y)$ as the only external check of whether $\tilde{y}$ is valid (step 6).
