# How submission 07 predicts speech valence and arousal

For each parliamentary speech, the model estimates **valence** (how positive or negative its tone is) and **arousal** (how intense its expression is). The organizers supply speeches and numerical features. The true speech-level scores are hidden. The general model learns a composite score built from linguistic features. The short-speech specialist learns the supplied dictionary valence. The specialist can change the ordering of valence predictions only for short remarks with little dictionary coverage.

## 1. Inputs and notation

Let $\mathcal T$ be the 869,896 training speeches and $\mathcal E$ the 372,812 test speeches. The subscript $i$ always denotes a speech. The target index $c$ is either $V$ for valence or $A$ for arousal.

| Symbol | Meaning |
|---|---|
| $t_i,\ p_i,\ \ell_i$ | Original-language text, parliament, and language of speech $i$ |
| $n_i,\ h_i$ | Word count and number of NRC emotion-dictionary hits |
| $d_{i,V},\ d_{i,A}$ | Supplied dictionary averages, `nrc_V_mean` and `nrc_A_mean` |
| $g_i\in\mathbb R^{50}$ | The 50 supplied GloVe feature values |
| $y_{i,c},\ \hat y_{i,c}$ | Hidden competition target and final prediction |
| $q_{i,c},\ m_{i,c},\ b_{i,c}$ | Composite training proxy, general ridge prediction, and calibrated baseline |
| $s_i$ | Short-speech specialist's predicted dictionary valence |

For any index set $J$, let $\bar u_J$ and $\sigma_J(u)$ be the mean and population standard deviation of a feature or score $u$ over $J$. Write $Z_J(u)_i=(u_i-\bar u_J)/\sigma_J(u)$. Standardization of a vector of features acts column by column. The specialist recovers integer $n_i$ and $h_i$ by applying `expm1` and rounding the supplied log-count columns. [Data handling](../src/experiments/short_valence.py#L36)

## 2. Build an observable training proxy for each target

Each target has three input signals $u_{i,c,1},u_{i,c,2},u_{i,c,3}$. The operands in the table are supplied dataset columns. [Signal definitions](../src/experiments/proxies.py#L39)

| Signal | Valence | Arousal |
|---|---|---|
| $u_{i,c,1}$ | $d_{i,V}+f_i(1-2v_i^-)$ | $d_{i,A}$ |
| $u_{i,c,2}$ | `−en_negative_positive_frame_ratio` | `ctx_high_arousal_fraction` |
| $u_{i,c,3}$ | `en_thanks_density + en_cooperation_density − en_confrontation_density` | `exclamation_density + repeated_punctuation_density` |

Here $f_i$ is the fraction of hits in a negation scope, and $v_i^-$ is their mean valence. The correction changes the contribution of each negated hit from its dictionary value $v$ to $1-v$.

To put the three signals on comparable scales, use a training reference set $J$. For a signal $u$ and observed value $x$, define its empirical mid-distribution value and normal score by

$$
F_{J,u}(x)=
\frac{\#\{j\in J:u_j<x\}+\tfrac12\#\{j\in J:u_j=x\}}{|J|},
\qquad
N_{J,u}(x)=\Phi^{-1}\!\left(
\operatorname{clip}\!\left(F_{J,u}(x),\frac{1}{2|J|},1-\frac{1}{2|J|}\right)
\right).
$$

Here $\Phi^{-1}$ is the standard normal quantile function. For arousal punctuation, $J_{i,A,3}=\{j\in\mathcal T:p_j=p_i\}$, so a speech's punctuation is compared with the transcription practices of its own parliament. For the other five signals, $J_{i,c,k}=\mathcal T$. Their equal-weight average gives the composite, which is standardized against the training speeches.

$$
a_{i,c}=\frac13\sum_{k=1}^{3}N_{J_{i,c,k},u_{\cdot,c,k}}(u_{i,c,k}),
\qquad
q_{i,c}=\frac{a_{i,c}-\bar a_{\mathcal T,c}}
{\sqrt{\frac{1}{|\mathcal T|-1}\sum_{j\in\mathcal T}(a_{j,c}-\bar a_{\mathcal T,c})^2}}.
$$

The sample standard deviation in this last expression matches the proxy implementation. Its training references also score test speeches. [Rank transform](../src/experiments/metrics.py#L32) · [Proxy fitting and prediction](../src/experiments/proxies.py#L74)

## 3. Train the general speech model

Draw a training sample $\mathcal B\subset\mathcal T$ of 75,000 speeches per parliament, totaling 300,000, with seed 42. Let $W_{\mathcal B}(t_i)$ be the TF–IDF vector of lowercase word unigrams and bigrams, hashed into $2^{20}$ bins, with sublinear term frequency. Both target regressions use the same feature vector and speech weight. Let $L_i$ denote the supplied log hit count, `nrc_hit_count_log`.

$$
x_i^{\mathrm{word}}=
\left[W_{\mathcal B}(t_i),\ 0.20\,Z_{\mathcal B}(g)_i\right],
\qquad
w_i=\frac{\eta_i}{\eta_i+5},
\qquad
\eta_i=\exp(L_i)-1.
$$

For each $c$, weighted ridge regression estimates an intercept $\beta_{0,c}$ and a coefficient vector $\beta_c$.

$$
(\hat\beta_{0,c},\hat\beta_c)=
\arg\min_{\beta_0,\beta}
\left\{\sum_{i\in\mathcal B}w_i
\left(q_{i,c}-\beta_0-\beta^\top x_i^{\mathrm{word}}\right)^2
+\alpha\|\beta\|_2^2\right\},
\qquad
m_{i,c}=\hat\beta_{0,c}+\hat\beta_c^\top x_i^{\mathrm{word}}.
$$

A zero-hit speech has zero weight in the regression loss. The implementation chose $\alpha=1$ from $\{1,3,10\}$ using the mean of the two correlations with the proxy on one held-out fold grouped by exact text. It then evaluated five grouped folds and refit on $\mathcal B$. The general model's IDF and feature scaling were fitted across $\mathcal B$ before this split, and the proxy references used all of $\mathcal T$. These details qualify its reported out-of-fold correlations of 0.874 for valence and 0.833 for arousal. [Sampling and training](../src/experiments/run.py#L83) · [Ridge and validation](../src/experiments/student.py#L47) · [Recorded results](EXPERIMENTS.md#5-results-run-of-2026-11-28-675-s-on-a-macbook-air-8-gb)

## 4. Form and calibrate the baseline

On the full test set, the valence baseline gives equal weight to the standardized composite proxy and the standardized general model. Arousal uses the general model alone. The cache names these two vectors `D_valence` and `C_arousal`. [Cache construction](../src/experiments/run.py#L119)

$$
r_{i,V}=Z_{\mathcal E}\!\left(Z_{\mathcal E}(q_{\cdot,V})+Z_{\mathcal E}(m_{\cdot,V})\right)_i,
\qquad
r_{i,A}=Z_{\mathcal E}(m_{\cdot,A})_i.
$$

Let $\mu_c=|\mathcal T|^{-1}\sum_{i\in\mathcal T}d_{i,c}$ be the training dictionary mean. The observed means were 0.559926 for valence and 0.461008 for arousal. The design sets scales $\tau_V=0.12$ and $\tau_A=0.11$. Calibration caps extreme test scores at four standard deviations, standardizes again, and clips the output to the submission range used by the team.

$$
v_{i,c}=\operatorname{clip}\!\left(Z_{\mathcal E}(r_{\cdot,c})_i,-4,4\right),
\qquad
b_{i,c}=\operatorname{clip}\!\left(\mu_c+\tau_c Z_{\mathcal E}(v_{\cdot,c})_i,0.02,0.98\right).
$$

The last clip can change the realized mean and spread. The calculation uses the distribution of test **predictions**, the training dictionary means, and the two fixed scales. Its inputs contain no leaderboard scores. [Calibration](../src/experiments/metrics.py#L63) · [Baseline assembly](../src/experiments/short_valence.py#L139)

## 5. Train the short-speech valence specialist

Form $\mathcal S$ from training speeches with $1\le n_i\le6$ and $h_i\ge1$. For grouping, normalize the text with Unicode NFKC and case folding, replace punctuation, underscores and spaces by single spaces, and trim. Drop empty phrase keys. Within each language and normalized phrase, retain the row with the most hits, breaking ties by original order. This gives **39,882** training representatives. The feature extractor uses the original `clean_text` spelling, including punctuation. [Training examples](../src/experiments/short_valence.py#L54)

Let $C_{\mathcal S}(t_i)$ be the TF–IDF vector of lowercase character sequences of lengths 2 through 5. A sequence must occur in at least three training representatives, and the vocabulary is capped at 90,000. With sublinear term frequency, define

$$
x_i^{\mathrm{char}}=
\left[C_{\mathcal S}(t_i),\ 0.15\,Z_{\mathcal S}(g)_i\right],
\qquad
\omega_i=\frac{\min(h_i,4)}{4}.
$$

This regression learns the supplied **dictionary valence** $d_{i,V}$. Fit its intercept and coefficients and predict $s_i$ by

$$
(\hat\theta_0,\hat\theta)=
\arg\min_{\theta_0,\theta}
\left\{\sum_{i\in\mathcal S}\omega_i
\left(d_{i,V}-\theta_0-\theta^\top x_i^{\mathrm{char}}\right)^2
+3\|\theta\|_2^2\right\},
\qquad
s_i=\hat\theta_0+\hat\theta^\top x_i^{\mathrm{char}}.
$$

Both ridge models leave the intercept unpenalized. The general model learns from the composite $q_{i,c}$, while the specialist learns from $d_{i,V}$ on short phrases. [Specialist fit](../src/experiments/short_valence.py#L74)

## 6. Produce the two submitted predictions

Define the eligible test speeches by $\mathcal G=\{i\in\mathcal E:1\le n_i\le6,\ h_i\in\{0,1\}\}$. For $i\in\mathcal G$, let $R_{\mathcal G}(u)_i$ be the ascending rank of $u_i$ within $\mathcal G$, using average ranks for ties. Compute

$$
k_i=0.80\,R_{\mathcal G}(b_{\cdot,V})_i+0.20\,R_{\mathcal G}(s)_i.
$$

The weight applies to **ranks**. To recover values on the submission scale, order eligible rows by increasing $k_i$, breaking ties by increasing $b_{i,V}$. Assign the smallest existing baseline valence to the first row, the second smallest to the second row, and so on. If rows tied on both inputs would receive different values, reserve their original values, remove those rows from the assignment, and repeat on the remaining rows using the original ordering keys. Denote the resulting assignment by $b^{*}_{i,V}$. [Tie handling](../src/experiments/short_valence.py#L119)

$$
\hat y_{i,V}=
\begin{cases}
b^{*}_{i,V},& i\in\mathcal G,\\
b_{i,V},& i\in\mathcal E\setminus\mathcal G,
\end{cases}
\qquad
\hat y_{i,A}=b_{i,A}\quad(i\in\mathcal E).
$$

The eligible speeches retain the same multiset of valence values, including their mean and variance. The specialist can improve valence agreement only by assigning those values to better-matched speeches. In the saved candidate, $|\mathcal G|=13{,}459$. The assignment changed **2,566 valence predictions** (502 zero-hit and 2,064 one-hit), or **0.69%** of all test speeches. Every arousal prediction equals the calibrated semantic baseline. [Recorded counts](EXPERIMENTS.md#9-short-speech-valence-specialist)

## 7. Interpret validation and reproduce the submission

The specialist uses five folds keyed by a hash of the normalized phrase, so spelling variants share a fold even across languages. Each fold refits the character vocabulary, IDF, feature scaling and regression on its training representatives. The first two checks measure mean absolute error against $d_{i,V}$. The third uses a dictionary-scored sibling as a surrogate, holds out the entire family, and averages the unmatched spellings within each language and family before measuring error. [Validation code](../src/experiments/short_valence.py#L85)

| Training check | Units evaluated | Specialist MAE | Reference MAE |
|---|---:|---:|---:|
| All scored short phrases | 39,882 | 0.0589 | 0.1000, training-fold language mean |
| One-hit short phrases | 5,763 | 0.1075 | 0.1507, training-fold language mean |
| Zero-hit spellings with a scored sibling | 11 families | 0.1752 | 0.1895, neutral score of 0.50 |

The competition evaluates each $c$ with Lin's concordance correlation coefficient. Over a scored set $J$, it is

$$
\operatorname{CCC}_{J,c}=
\frac{2\operatorname{Cov}_J(y_{\cdot,c},\hat y_{\cdot,c})}
{\sigma_J^2(y_{\cdot,c})+\sigma_J^2(\hat y_{\cdot,c})
+(\bar y_{J,c}-\overline{\hat y}_{J,c})^2}.
$$

The local checks measure agreement with dictionary-derived targets. The hidden $y_{i,c}$ are required to compute competition CCC. At the time of this write-up, submission 07 had passed file validation and had no recorded leaderboard score. The earlier uploaded stack scored 0.31 for valence and 0.59 for arousal. [Metric implementation](../src/experiments/metrics.py#L21) · [Submission history](EXPERIMENTS.md#7d-leaderboard-results-and-score-based-stacking)

Run these commands from the repository root with the training and test Parquet files in `data/parquet/` and the official ID template in `data/raw/y_test_zero.csv`. The first builds the baseline cache and can be skipped when that cache is available.

```bash
python3 -m src.experiments.run
python3 -m src.experiments.short_valence --validate
```

The second command saves the fitted specialist to `models/short_valence.joblib` and writes `submissions/candidates/sub_07_short_valence.csv`. The CSV contains `id`, `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean` in official template order. The submission validator checks its columns, row count, IDs and finite predictions. [Output and validation](../src/experiments/short_valence.py#L158)
