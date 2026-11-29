# Hi!ckathon #7 — Group 61 — Deliverable 3: Parliamentary Emotionality Observatory

> *The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.*

## Links

- **Live Web Platform:** https://youss-ben.github.io/hickathon-ai-democracy-group-61/
  *(Direct app URL: https://youss-ben.github.io/hickathon-ai-democracy-group-61/web/)*
- **GitHub Repository:** https://github.com/youss-ben/hickathon-ai-democracy-group-61

---

## Overview

**Observatoire Parlementaire** is an interactive, trilingual (**FR / EN / IT**) editorial web platform exploring emotionality across **125,000 real parliamentary speeches (1988–2026)** from **5 legislatures** (*Assemblée nationale*, *Sénat*, *UK House of Commons*, *US Congress*, and *Parlamento Italiano*) and **10 policy themes**.

### Key Features

1. **5-Parliament Interactive Explorer** — Compare Aggressiveness, Emotional Intensity, and Positivity across chambers and policy themes (0–100 scale), highlighting national fault lines (Immigration in France, International & Defence in the US/UK, Health & Immigration in Italy).
2. **Multilingual Word Decoder (462 Concepts — FR / EN / IT)** — Inspect how heated political terms appear in real parliamentary debates, paired with definitions and representative speech excerpts.
3. **Live In-Browser Speech Tester** — Citizens and journalists can paste or type any political quote to score it live directly in the browser using a compact client-side Multilingual BERT model (`Xenova/bert-base-multilingual-uncased-sentiment`, zero backend server or paid API).
4. **Econometric Synthesis** — Interactive visualization of our Fixed-Effects OLS & Shift-Share decomposition findings showing that emotional intensity escalates fastest on **Digital, AI & Information** (99.8% statistical confidence) while classic economic debates have cooled.

---

## Running Locally

No build step or API keys are required:

```bash
git clone https://github.com/youss-ben/hickathon-ai-democracy-group-61.git
cd hickathon-ai-democracy-group-61
python -m http.server 8000
```

Then open http://localhost:8000/web/ in any modern browser (or open `web/index.html` directly — all pre-aggregated data is also bundled offline in `web/data/bundle.js`).

---

## Team — Group 61

- **Youssef Benaddi** (IP Paris — M2 Data Science)
- **Erwann Francietta** (IP Paris — M2 Data Science)
- **Marco Neaime** (IP Paris — M2 Data Science)
- **Ulas Imma** (HEC Paris — MEF)
- **Basile Hannebelle** (HEC Paris — MEF)
- **Senghak Rou** (ENSAE — Engineering)
