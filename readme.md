# Arabic Aspect-Based Sentiment Analysis (ABSA)

## Overview

This project implements Aspect-Based Sentiment Analysis for Arabic reviews using transformer models.
The goal is to predict:

* Aspects present in a review
* Sentiment for each aspect (positive, negative, neutral)

---

## Model

We use:

```text
UBC-NLP/MARBERTv2
```

* Designed for Arabic dialects (including Egyptian)
* Fine-tuned for multi-aspect classification
* Each aspect has a separate classification head
* Classes: `absent`, `positive`, `negative`, `neutral`

---

## Input Format

Each sample is formatted as:

```text
Category: <business_category>. Review: <review_text>
```

This provides context to improve aspect prediction.

---

## Training Pipeline

### 1. Clean Labeled Data

* Remove duplicates
* Normalize Arabic text
* Remove invalid or empty samples

---

### 2. Pseudo-Label Unlabeled Data

We run the trained model on unlabeled data to generate:

* Predicted aspects
* Predicted sentiments

We then filter predictions based on confidence.

---

### 3. Neutral-Focused Sampling

To improve performance on neutral sentiment (the weakest class), we construct a balanced pseudo dataset:

* Target size: ~300 samples
* ~75% contain at least one neutral sentiment
* Priority is given to:

  * Real neutral (e.g., `food: neutral`)
  * Limited use of trivial neutral (`general`, `none`)
* Remaining samples are positive/negative

---

### 4. Final Training

We combine:

```text
clean labeled data + selected pseudo-labeled data
```

Training setup:

* Low learning rate
* Early stopping
* Few epochs (to avoid overfitting)

---

## Key Observations

* Model overfits quickly → best performance occurs early
* Aspect detection is the main limitation
* Sentiment prediction is strong, especially for positive/negative
* Neutral improves significantly after pseudo-labeling

---

## Results (from the recorded notebook outputs)

Numbers below are printed in `train_mar_bert_model.ipynb` (2,022 training reviews, 500 validation reviews, 10 epochs, MARBERTv2, one run).

| Epoch | Validation macro F1 |
|---|---|
| 1 | 0.608 |
| 2 | 0.727 |
| 5 | 0.730 |
| 8 (best, saved) | **0.759** |
| 10 | 0.758 |

Per-aspect micro F1 over positive/negative/neutral, on the validation reviews where the aspect is present in the gold labels (support in brackets): service 0.93 (253), delivery 0.88 (48), app experience 0.86 (120), food 0.85 (102), ambiance 0.83 (100), general 0.82 (74), price 0.81 (80), cleanliness 0.79 (51).

How to read these numbers honestly:
- The metric scores sentiment on aspects that are really present. It is not a full aspect-detection plus sentiment score, and false aspects are not penalised.
- The best epoch was picked on this same validation set, so the figure is optimistic. There were no labels for a separate test set.
- Neutral is the weak class: it has very few validation examples (0 to 12 per aspect), and several aspects score 0.00 on neutral.
- The competition placement above (30th of 150) comes from the organizers' hidden test, not from these numbers.

## Competition context

* Built by a **team of three** for the **DeepX AI Competition 2025** (Nile University).
* Reported placement: **30th out of 150 teams** (top 20%).

## Repository contents

* `data_preparation.ipynb` - cleaning, normalization and pseudo-labeling pipeline
* `data_exploration.ipynb` - dataset exploration and plots
* `train_mar_bert_model.ipynb` - MARBERTv2 fine-tuning with per-aspect heads
* `inference.py` - Gradio demo app for aspect + sentiment prediction

**Not included, on purpose:**

* Trained weights (`absa_best.pt`, ~660 MB) - too large for GitHub. Re-train with `train_mar_bert_model.ipynb` to produce your own.
* The competition dataset (`dataset_combined.csv`) and `predictions.json` - organizer data, not ours to redistribute.
* `venv/` - local environment.

## Requirements

Python 3.10+ with: `torch`, `transformers`, `gradio`, `pyarabic`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `tqdm`.

To try the demo after training (or with the weights file placed next to it):

```bash
python inference.py
```
