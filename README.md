# Hi!ckathon #7 — AI & Democracy (Group 61)

> *The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.*

Repository for **Group 61** participating in **Hi! PARIS Hi!ckathon #7 (AI & Democracy)**, Nov 27–30, 2026 at ENSTA Paris.

- **Live Web Observatory (Deliverable 3):** https://youss-ben.github.io/hickathon-ai-democracy-group-61/
- **Task 1 Best HFactory Leaderboard Score:** **0.36** Valence / **0.59** Arousal (Lin's CCC, zero `y_train`, zero pre-trained models, zero AutoML)

---

## Live Code Assessment (10,000 rows — One Command)

`run_live_assessment.py` reproduces our exact final HFactory submission (`sub_12_best_V_comb_A_stack`, **0.36 Valence / 0.59 Arousal**) on `data/sample_x_test.csv`:
- **Valence:** `lgbm_v4` (5-fold GroupKFold TF-IDF + Ridge + LightGBM) + CCC moment calibration (`mean=0.535, std=0.165`)
- **Arousal:** Score-based linear stack (`lgbm_v3` `+0.34`, `lgbm_v2` `-0.45`, `SemanticStudent` `+0.22`) rescaled to `sub_03` moments (`mean=0.4738, std=0.1064`)

Run directly from the repository root:

```bash
# Install dependencies (once)
pip install -r requirements.txt

# Fast live inference using the exact 4-model final ensemble (~15 seconds)
python run_live_assessment.py

# Or full end-to-end live train + predict from scratch on 10,000 rows (~32 seconds)
python run_live_assessment.py --retrain
```

---

## Project Structure

```text
hickathon-ai-democracy-group-61/
├── run_live_assessment.py         # 1-command live code-assessment runner (10,000 rows)
├── index.html                     # Root redirect to web/ for GitHub Pages
├── requirements.txt               # Python dependencies
├── src/
│   ├── config.py                  # Shared paths, columns, target names, parliament maps
│   ├── data/
│   │   └── convert_to_parquet.py  # Fast CSV -> Parquet converter
│   ├── modeling/                  # Deliverable 1: Unsupervised -> Supervised Task 1 pipeline
│   │   ├── features.py            # Shared feature engineering (leak-free)
│   │   ├── train.py               # GroupKFold TF-IDF + Ridge -> LightGBM + Lin's CCC calibration
│   │   ├── predict.py             # Modular inference entrypoint
│   │   ├── proxy.py               # Rank-normal proxy helpers
│   │   └── validate_submission.py # Strict 372,812-row HFactory CSV validator
│   ├── experiments/               # Task 1 experiments, semantic student & score-based stacking
│   │   ├── proxies.py             # Theory-driven rank-normal proxies
│   │   ├── student.py             # GroupKFold semantic Ridge student (no proxy features)
│   │   ├── short_valence.py       # Short-speech valence specialist
│   │   ├── stack.py               # Score-based linear stacking (LB 0.36 V / 0.59 A)
│   │   └── run.py                 # Reproducible experiment runner
│   └── analysis/                  # Deliverable 2 & 3: Task 2 Democracy Analysis
│       ├── theme_tagger.py        # Multilingual (FR / EN / IT) 10-theme speech tagger
│       ├── emotionality_trends.py # Shift-Share decomposition + Fixed-Effects OLS (HC1 SEs)
│       ├── export_web_data.py     # Export 5-parliament analytics (incl. Italy) to web/data/
│       └── build_word_index.py    # Build 462-concept multilingual word decoder index
├── notebooks/
│   ├── 01_eda_corpus_overview.ipynb               # Corpus-level EDA & duplicate audit
│   ├── 02_eda_dictionaries_and_parliaments.ipynb  # Feature families, themes & 5-parliament EDA
│   └── 03_task2_democracy_analysis.ipynb          # Full Task 2 econometric analysis & plots
├── web/                           # Deliverable 3: Trilingual (FR/EN/IT) Interactive Observatory
│   ├── index.html                 # Editorial web app + Word Decoder + live Multilingual BERT sandbox
│   └── data/                      # Pre-aggregated JSON & offline bundle.js (125k speeches, 5 parliaments)
├── docs/
│   ├── README.md                  # Deliverable 2 checklist (2p Scientific Paper + 1p White Book)
│   ├── METHOD.md                  # Formal Task 1 weak-supervision methodology
│   ├── EXPERIMENTS.md             # Full experiment log & known-groups validation
│   ├── SUB_07_PIPELINE.md         # Detailed short-speech specialist documentation
│   └── figures/                   # High-resolution Task 2 figures (fig1–fig4)
├── data/                          # Local competition datasets (GITIGNORED — never committed)
├── models/                        # Saved model artifacts (GITIGNORED)
├── submissions/                   # Generated leaderboard CSVs (GITIGNORED)
└── LICENSE                        # LGPL v3
```

---

## Branches Overview

- **`main`** — Clean, production-ready branch (always runnable for live assessment & hosts GitHub Pages).
- **`task1/modeling`** — Task 1 predictive modeling & experiments.
- **`task2/democracy-analysis`** — Task 2 econometric analysis, notebooks, and figures.
- **`task3/web-observatory`** — Deliverable 3 interactive trilingual web platform.

---

## Key Competition Rules Compliance

- **No pre-trained models & no AutoML** in Task 1 predictive modeling or Task 2 dataset analytics (Article 7 & 7 ter).
- **No paid AI APIs or personal GPUs.**
- **No dataset files committed** to GitHub (`data/`, `models/`, `submissions/` strictly gitignored).
- **Strict page limits** for Deliverable 2: Scientific Paper ≤ **2 pages**, White Book ≤ **1 page**.
