# Hi!ckathon #7 — AI & Democracy (Group 61)

> *The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.*

Repository for **Group 61** participating in **Hi! PARIS Hi!ckathon #7 (AI & Democracy)**, Nov 27–30, 2026 at ENSTA Paris.
When shared publicly, this project references the official **Hi!ckathon #7** GitHub repository.

---

## Project Structure

```text
hickathon-ai-democracy-group-61/
├── src/
│   ├── config.py                  # Shared paths, targets, constants
│   ├── data/
│   │   └── convert_to_parquet.py  # Fast CSV -> Parquet conversion
│   ├── modeling/
│   │   ├── predict_semantic.py    # Task 1 live code-assessment entrypoint (docs/TASK1_LIVE_INFERENCE.md)
│   │   ├── predict.py             # LightGBM inference (bundles retrained approx.; docs/TASK1_LOWMEM_RECONSTRUCTION.md)
│   │   └── validate_submission.py # Strict leaderboard CSV validator (372,812 rows)
│   └── analysis/
│       └── theme_tagger.py        # Multilingual (FR/EN/IT) 10-theme speech tagger
├── notebooks/                     # Personal EDA notebooks: notebooks/<name>_<topic>.ipynb
├── web/
│   └── index.html                 # Deliverable 3: Interactive web platform (GitHub Pages)
├── docs/
│   └── README.md                  # Deliverable 2: 2p Scientific Paper + 1p White Book guide
├── data/                          # Local datasets (GITIGNORED - never commit!)
├── models/                        # Saved models (GITIGNORED)
├── submissions/                   # Generated leaderboard CSVs (GITIGNORED)
├── requirements.txt
└── LICENSE                        # LGPL v3
```

---

## Team Git Workflow (One Branch per Person)

1. **Clone & create your personal branch** (do this once):
   ```bash
   git clone https://github.com/youss-ben/hickathon-ai-democracy-group-61.git
   cd hickathon-ai-democracy-group-61
   git checkout -b feat/<your-name>-<role>   # e.g. feat/youssef-modeling
   ```
2. **Work in your own folder/files** (`src/modeling/`, `src/analysis/`, `web/`, `docs/`, or `notebooks/<your-name>_*.ipynb`) to avoid merge conflicts.
3. **Commit & push often** (every 1–2 hours):
   ```bash
   git add <files>
   git commit -m "Short clear description"
   git push -u origin feat/<your-name>-<role>
   ```
4. **Sync with `main` every 3–4 hours** (don't wait until Sunday afternoon!):
   ```bash
   git checkout main
   git pull origin main
   git checkout feat/<your-name>-<role>
   git merge main
   ```
5. **Merge working milestones into `main`** via GitHub Pull Request so `main` stays **always runnable** for Sunday's 4:00 PM live code assessment.

---

## Key Competition Rules (Quick Reminders)

- **Hard deadline:** Sunday, Nov 29 at **4:00 PM** on HFactory (max **10** leaderboard submissions).
- **Live Code Assessment:** Sunday **4:00–5:00 PM** — code must run live on 10,000 rows (`sample_x_test.csv`).
- **No pre-trained models** for Task 1 predictive modeling & **no AutoML** (`AutoGluon`, `H2O AutoML`, `auto-sklearn`, `FLAML`, `TPOT`).
- **No paid AI APIs or personal GPUs** — use HFactory compute.
- **Strict page limits:** Scientific Paper ≤ **2 pages** (Sections I, III, IV); White Book ≤ **1 page** (Section II).
- **Never commit dataset files** to GitHub.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Convert raw CSVs in data/ to Parquet for fast loading
python -m src.data.convert_to_parquet

# 2. Validate a leaderboard submission against y_test_zero.csv
python -m src.modeling.validate_submission --pred submissions/sub_01.csv --template data/y_test_zero.csv

# 3. Dry-run live code assessment on 10,000 rows (Semantic Student C; see docs/TASK1_LIVE_INFERENCE.md)
python3 -m src.modeling.predict_semantic predict --input data/samples/sample_x_test.csv --output submissions/live/preds_10k.csv
```
