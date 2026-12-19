# Digital Distraction, Academic Decline

**Social media use, sleep, mental health and academic impact among 705 students: a CRISP-DM project with hypothesis testing, an early-warning classifier and behavioural personas.**

Universities rarely see *when* digital habits start to harm students until grades have already slipped. This project asks which behaviours are linked to students reporting that social media hurts their studies, tests those links formally, builds a questionnaire-free early-warning model, and segments students into personas that each map to a proportionate intervention.

---

## Key findings

| | |
|---|---|
|  **Usage & sleep are the levers** | Students reporting academic impact use social media **1.7 h/day more** and sleep **1.5 h/night less** (both large effects, p < 10⁻⁶³). In a multivariable model, each extra hour of use multiplies the odds of reporting impact by **~7**; each extra hour of sleep cuts them by **two-thirds**, and each effect holds after controlling for the other. |
|  **Gender doesn't matter; platform does** | No gender difference in impact (65% vs 63%) or usage after Holm correction. Platform is strongly associated (Cramér's V = 0.55): TikTok 94% and WhatsApp 100% vs LinkedIn 0% and Facebook 30%. |
|  **Hidden effects revealed by adjustment** | At the *same* usage and sleep, students **in a relationship** have ~85% lower odds of reporting impact, and **graduates** have ~2.3× higher odds than undergraduates, even though their raw rate is lower. |
|  **Target proxy leakage** | `addicted_score` alone predicts the target with AUC 0.997 (≤ 5 → always "No", ≥ 7 → always "Yes"). The original "97.7% accurate" model was largely restating the questionnaire. |
|  **Honest early-warning model** | Gradient Boosting on **usage, sleep, platform and demographics only** (no psychological survey): hold-out **ROC AUC 0.969**, precision 0.95, recall 0.89. |
|  **Four risk-tiered personas** | Mindful Minimalists (14%) → Balanced Scrollers (26%) → Strained Socialites (33%) → Burnouts in Progress (26%). Reported impact runs **0% → 17% → 100% → 100%**, so **six in ten students** are in the two highest-risk tiers. |

<p align="center">
  <img src="reports/figures/02_impact_rate_by_group.png" width="90%"><br>
  <img src="reports/figures/03_adjusted_odds_ratios.png" width="48%"> <img src="reports/figures/06_personas.png" width="48%">
</p>

---

## CRISP-DM roadmap

| Phase | Notebook | What's inside |
|---|---|---|
| 1 · Business Understanding | [`01_business_and_data_understanding`](notebooks/01_business_and_data_understanding.ipynb) | Problem, objectives, success criteria, ethics |
| 2 · Data Understanding | [`01`](notebooks/01_business_and_data_understanding.ipynb) · [`02_exploratory_data_analysis`](notebooks/02_exploratory_data_analysis.ipynb) | Quality audit (found a hidden duplicate), univariate, bivariate and multivariate EDA |
| 2 · Data Understanding | [`03_hypothesis_testing`](notebooks/03_hypothesis_testing.ipynb) | 12 pre-specified hypotheses, assumption checks, Holm correction, effect sizes, multivariable logistic regression |
| 3 · Data Preparation | [`04_data_preparation`](notebooks/04_data_preparation.ipynb) | Cleaning, feature engineering, leakage analysis, feature-set design |
| 4 · Modelling | [`05_modeling_classification`](notebooks/05_modeling_classification.ipynb) | 4 models × 3 feature sets (5-fold CV), threshold selection, hold-out evaluation with bootstrap CIs, permutation importance, error analysis |
| 4 · Modelling | [`06_modeling_segmentation`](notebooks/06_modeling_segmentation.ipynb) | PCA, k selection (elbow, silhouette, Davies–Bouldin, stability), risk-ranked personas, external validation |
| 5 · Evaluation / 6 · Deployment | [`07_evaluation_and_deployment`](notebooks/07_evaluation_and_deployment.ipynb) | Success-criteria scorecard, limitations, scoring pipeline, hand-off files, monitoring plan |

## Hypothesis tests at a glance

α = 0.05, Holm–Bonferroni across all 12 tests; non-parametric primary tests with parametric robustness checks.

| ID | Hypothesis | Result | Effect |
|---|---|---|---|
| H1–H4 | Impacted students use more, sleep less, have worse mental health and higher addiction | ✅ all rejected H₀ | large (r = 0.77–0.99) |
| H5 | More usage ↔ less sleep | ✅ | ρ = −0.81 |
| H6 | More addiction ↔ worse mental health | ✅ | ρ = −0.95 |
| H7 | Impact depends on gender | ❌ | V = 0.03 |
| H8 | Impact depends on platform | ✅ | V = 0.55 |
| H9 | Impact depends on academic level | ✅ | V = 0.12 (small) |
| H10 | Addiction differs by relationship status | ❌ | ε² = 0.007 |
| H11 | Usage differs by gender | ❌ (significant before correction only) | r = 0.07 |
| H12 | Mental health differs across sleep bands | ✅ | ε² = 0.54 |

Full table: [`reports/hypothesis_test_results.csv`](reports/hypothesis_test_results.csv)

## Repository structure

```
social-media-and-academics/
├── data/
│   ├── raw/students_social_media_addiction.csv   # original survey (705 × 13)
│   └── processed/                                # generated: cleaned + engineered
├── notebooks/
│   ├── 01 … 07_*.ipynb                           # CRISP-DM phases
│   └── archive/00_original_analysis.ipynb        # first version, kept for reference
├── src/social_media_academics/
│   ├── config.py        # paths, column groups, feature sets, palette
│   ├── data.py          # loading, validation, cleaning, quality checks
│   ├── features.py      # engineered features (bins, groupings, ratios)
│   ├── stats.py         # hypothesis tests, effect sizes, Holm, adjusted odds ratios
│   ├── modeling.py      # leak-free pipelines, CV comparison, thresholding, importance
│   ├── clustering.py    # risk-ranked persona segmenter + k-selection/stability
│   ├── viz.py           # consistent plotting helpers
│   └── pipeline.py      # train / score CLI (deployment)
├── tests/               # pytest suite (25 tests)
├── models/              # generated: trained bundle
├── reports/
│   ├── figures/         # every figure used in the notebooks
│   ├── model_metrics.json, model_comparison_cv.csv, hypothesis_test_results.csv
│   └── segments/        # generated: per-persona hand-off files
├── pyproject.toml
└── requirements.txt
```

## Quickstart

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt

# 2. Tests
pytest

# 3. Train the deployment bundle (writes models/ and reports/model_metrics.json)
python -m social_media_academics train

# 4. Score a survey file (same columns as the raw data)
python -m social_media_academics score --input data/raw/students_social_media_addiction.csv \
                                       --output reports/scored_students.csv

# 5. Re-run the notebooks top to bottom
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

The notebooks find `src/` automatically, so `pip install -e .` is optional for them.

## Data

[**Students' Social Media Addiction**](https://www.kaggle.com/datasets/dilipkumarkunri/students-social-media-addiction) survey (Kaggle): 705 students aged 18–24 from 110 countries. One record per student, covering daily usage, main platform, sleep, self-rated mental health, relationship status, social-media conflicts, an addiction score, and whether the student feels social media affects their academic performance (the target).

## Limitations

- **Possibly synthetic data.** Near-deterministic thresholds, platforms with 0% or 100% impact, and perfectly linear streaks in scatter plots suggest the data are partly generated. The *method* transfers to a real campus; the exact numbers probably won't.
- **Self-reported target.** The model predicts *perceived* academic impact, not grades.
- **Cross-sectional.** All findings are associations, not causal effects.
- **Uneven sampling.** Small per-country samples; only 27 high-school students.

See NB 07 for deployment guidelines (consent, human-in-the-loop, fairness checks) and the monitoring plan.
