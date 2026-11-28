# Feature Guide: what the 214 numbers mean

> The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
>
> Internal team document. Based on `data/metadata/Features_dictionary_EN_FR.xlsx`. The formulas were checked by recomputing them on the 10k rows of `sample_x_test.csv`.

## 1. The big picture

Each row is **one speech**. The organisers turned each speech into **214 numbers** that describe it, so a model can work with numbers instead of raw text.

| Columns | Type | What it is |
|---|---|---|
| `id` | integer | Row identifier. Train IDs are 0–869,895; test IDs are 869,896 and up. |
| `clean_text` | text | The speech in its original language (FR, EN or IT). |
| `date` | text | Date of the sitting. |
| `source` | text | `assemblee`, `senat`, `uk_commons` or `us_congress`. Not present in the Italian file. |
| **214 other columns** | numbers (float32) | Features computed from the text. |

**Two texts were used to compute the features:**
- **Original text** (`clean_text`), used for families **A** and **F**. We have this text, and we recomputed these features exactly.
- **An English translation** (`text_en`), used for families **B, D, G and H**. **We do NOT have this translation.** French and Italian speeches were machine-translated to English before scoring. As a result, we cannot recompute these features ourselves for FR or IT speeches.

## 2. The 6 feature families

### A. Basic text statistics: 29 columns, original text
*"How long is it, and what does the punctuation look like?"*

| Group | Columns | Plain meaning |
|---|---|---|
| Length | `log_n_characters`, `log_n_tokens`, `log_n_words`, `log_n_sentences` | Size of the speech. Stored as **ln(1 + count)**, so convert back with `exp(x) - 1`. For example, 3.0 ≈ 19 words and 5.0 ≈ 147 words. |
| Word shape | `mean/std/median/max_word_length` | Long words suggest technical or formal language. |
| Sentence shape | `mean/std_words_per_sentence` | Long sentences suggest written-style, formal speech. |
| Vocabulary richness | `type_token_ratio`, `hapax_type_fraction` | Share of distinct words. 1.0 means no word repeats. |
| Style | `uppercase_word_fraction`, `numeric_token_fraction` | Shouting in capitals; numbers and figures. |
| Punctuation | `question_density`, `exclamation_density`, `comma_density`, … | Number of `?`, `!`, `,` etc. **per 100 tokens**. |
| Yes/no flags | `question_present`, `exclamation_present`, `interruption_cue_present` | 1 if present, 0 otherwise. |
| Negation | `negation_word_fraction` | Share of words like *not, never, pas, jamais*. |

**Emotion signal:** `!` and repeated punctuation (`?!`, `!!`) suggest **high arousal**.

### B. NRC emotion lexicon: 32 columns, English translation
*"What is the average emotion of the words used?"* **This family is the most important for our task.**

The NRC-VAD lexicon is a dictionary of about 20,000 English words. Humans rated each word on three scales from 0 to 1:
- **V (valence):** unpleasant (0) to pleasant (1). For example, *murder* ≈ 0.05 and *happy* ≈ 0.95.
- **A (arousal):** calm (0) to excited (1). For example, *calm* ≈ 0.1 and *furious* ≈ 0.95.
- **D (dominance):** powerless (0) to in control (1).

For each speech, the organisers looked up every word they could find and summarised the scores:

| Column pattern (×3 for V, A, D) | Plain meaning |
|---|---|
| `nrc_X_mean`, `nrc_X_median` | Average or typical word score. **This is the baseline prediction.** |
| `nrc_X_min`, `nrc_X_max`, `nrc_X_q10`, `nrc_X_q90` | The most negative and most positive words, ignoring extremes. |
| `nrc_X_std` | How mixed the emotions are. |
| `nrc_X_fraction_below_040` / `above_060` | Share of clearly low or clearly high words. |
| `nrc_X_mean_abs_neutral` | How far from neutral (0.5) the words are on average, in either direction. |
| `nrc_hit_count_log`, `nrc_word_coverage` | How many words were found in the lexicon. Low coverage means the scores are unreliable. |

When **no word is found**, the mean, min, max etc. are set to **0.5** (neutral) and std to 0. This affects 0.8% of speeches.

### D. GloVe meaning vector: 50 columns, English translation
*"What is the speech about?"*

`glove_mean_00` … `glove_mean_49` are the average of 50-number "meaning fingerprints" of the words. Speeches on similar topics get similar fingerprints. **A single coordinate has no human meaning.** Don't try to interpret `glove_mean_17` alone; use all 50 together as model inputs or for clustering. They mainly capture **topic**, not emotion.

### F. "Native" rhetorical cues: 37 columns, original text
*"How does the speaker talk?"* These count words from small **French + English** word lists.

| Group | Columns | Plain meaning |
|---|---|---|
| Pronouns | `native_first_singular/first_plural/second_person/third_person_density` | Use of *I* vs *we* vs *you* vs *they*. |
| Attitude | `native_obligation/possibility/uncertainty/certainty_density` | *must*; *could*; *perhaps*; *clearly*. |
| Logic | `native_contrast/cause/conditional_density` | *but*; *because*; *if*. |
| Framing | `native_positive_frame_density`, `native_negative_frame_density` | *progress, success* vs *crisis, threat*. |
| Parliament events | `native_applause_cue`, `native_laughter_cue`, `native_interruption_cue` | 1 if the transcript notes applause, laughter or heckling. **This is an arousal signal.** |
| Punctuation position | `native_question/exclamation_first_quarter`, `_last_quarter`, `native_end_question/exclamation` | Where `?` and `!` appear in the speech. |
| Text form | `native_nonascii/digit/long_word/titlecase…` | Accents, numbers, long words, capitalised words. |

"Density" means **count ÷ number of words**. A word here is a run of letters, which may be joined by `'` or `-`, so *l'avis* and *porte-parole* each count as one word.

⚠️ **Not usable for Italian.** The lists only contain FR and EN words, so for example `native_first_plural_density` is 0 for 100% of Italian speeches. Use the `en_*` version for Italy.

### G. English rhetorical cues: 38 columns, English translation
Same idea as F, but on the English translation, with more categories:
`en_thanks_density` (politeness), `en_confrontation_density` (*oppose, condemn, accuse*), `en_cooperation_density` (*agree, support, together*), `en_intensifier_density` (*very, extremely*), `en_downtoner_density` (*slightly, somewhat*), `en_hedging_density`, `en_evidence_density`, `en_future/past_density`, position variants (`en_negation_first_third` …), and `en_negative_positive_frame_ratio`. The last one equals **0.5 when there are no frame words** and approaches **1 when the speech is mostly negative framing**.

These work for **all languages**, including Italian, because everything was translated first.

### H. Context-aware emotion: 28 columns, English translation + NRC
*"Where and how do the emotional words appear?"* These fix the weaknesses of a plain average.

| Group | Columns | Plain meaning |
|---|---|---|
| Emotion mix | `ctx_negative_high_arousal_fraction` (anger/fear words), `ctx_positive_high_arousal_fraction` (excitement words), `ctx_extreme_negative/positive_fraction`, `ctx_high_arousal_fraction` | Share of strong emotion words. |
| Intensity | `ctx_lexical_emotional_magnitude_mean`, `ctx_valence/arousal_abs_neutral_q90` | How far from calm and neutral. |
| Negation | `ctx_negation_scope_*` | Emotion words in the **4 words after** *not/never*. "not **good**" means the good word is probably reversed. |
| Intensifiers | `ctx_intensifier_scope_*` | Emotion words in the **3 words after** *very/extremely*. |
| Punctuation context | `ctx_before_exclamation_arousal_mean`, `ctx_after_question_valence_mean` | Arousal of words just before a `!`; valence just after a `?`. |
| Flow | `ctx_emotional_run_mean/max`, `ctx_valence/arousal_abs_adjacent_change`, `ctx_mixed_valence_local_fraction` | Long streaks of emotional words; emotional ups and downs. |
| Position | `ctx_emotional_word_density_first_third` / `last_third`, `ctx_emotional_first_last_gap` | Does the speech get more emotional towards the end? (gap = last − first) |

Fallback: means default to **0.5**, fractions to **0**.

### Missing: E and I, 128 columns (`tfidf_svd_*`, `char_tfidf_svd_*`)
These are in the dictionary but **not in the data**. They were "fitted on TRAIN", so we could rebuild them ourselves from `clean_text` with scikit-learn's `TfidfVectorizer` + `TruncatedSVD` if useful.

## 3. Cheat sheet: how to read a number

| Unit in the dictionary | How to read it |
|---|---|
| Log-count | `exp(x) − 1` gives the real count. |
| Per 100 tokens | 5.0 means 5 of every 100 tokens. |
| Fraction [0,1] | A share. 0.25 means 25%. |
| Binary 0/1 | No / yes. |
| Score [0,1] (NRC) | 0.5 is neutral; above is more pleasant, aroused or dominant. |
| Embedding (GloVe) | Not interpretable alone. |

## 4. Real examples from `sample_x_test.csv`, and what they teach us

| Speech | nrc_V_mean | nrc_A_mean | Lesson |
|---|---|---|---|
| *"En rien !"* (2 words) | 0.33 | **0.00** | An exclamation, yet arousal is 0. Very short speeches give unreliable lexicon scores. |
| *"Merci, madame la députée. La parole est à Mme la ministre de l'écologie, du développement durable et de l'énergie."* | **0.70** (very high) | 0.44 | Purely procedural, but topic words (*ecology, sustainable development, energy, thanks*) are "positive" in the lexicon. **The lexicon confuses topic with emotion. This is a bias to discuss in the paper.** |
| *"Instantanément ! L'argent est là ! Il n'y a aucun problème !"* | 0.61 | 0.47 | Sarcastic and agitated, but the lexicon sees *money, no problem* as positive and calm. Negation and irony are missed. |
| *"What steps the Government is taking to tackle the increased terrorism threat…"* | 0.47 | 0.59 | A neutral question that sounds alarming because of *terrorism, threat*. `ctx_negative_high_arousal_fraction` = 0.25. |

## 5. Key takeaways for modelling

1. **`nrc_V_mean` / `nrc_A_mean` are the baseline.** Most other emotion features refine them.
2. **For arousal, look beyond words**: `!`, `exclamation_density`, applause/laughter/interruption cues, `ctx_before_exclamation_arousal_mean`, `ctx_high_arousal_fraction`.
3. **For valence, correct for negation** (`ctx_negation_scope_*`) and framing (`en_negative_positive_frame_ratio`, `en_confrontation_density`, `en_thanks_density`).
4. **Weight by reliability**: `nrc_word_coverage` and `log_n_words`. Very short speeches are noisy, and 8.6% have 5 words or fewer.
5. **GloVe is topic, not emotion.** Useful for controlling for topic in the analysis (Task 2).
6. **Translation is a hidden step**: FR/IT emotion scores depend on machine-translation quality. Discuss this in the bias section.
