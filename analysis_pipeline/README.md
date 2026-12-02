# CommerceIQ: Predicting Future Product Engagement from Early Customer Reviews

DS5110 project. Uses the Amazon Reviews 2023 dataset (Video Games category) to study whether a
product's earliest reviews predict later engagement, how early predictions become reliable,
and whether early ratings reflect later satisfaction.

## Setup
1. Install Python 3.10+ and run `pip install -r requirements.txt`.
2. Download `Video_Games.jsonl.gz` (review) and `meta_Video_Games.jsonl.gz` (meta) from
   https://amazon-reviews-2023.github.io/ and place them in `data/raw/` (do not unzip).

## Run order
Run the notebooks from the project folder, in this order. Each saves its outputs to `data/processed/`.

| Notebook | Contents |
|---|---|
| `01_explore_data` | Cleaning, start dates, windows, labels, splits, features, prediction models, SHAP |
| `02_rating_stability` | Wilcoxon test, effect sizes, rating-change regression |
| `03_forecasting` | Weekly series, ETS/ARIMA vs naive baselines, rolling evaluation |
| `04_text_analysis` | VADER sentiment, TF-IDF terms, LDA topics, product type |
| `05_text_in_models` | Text and product-type features in models, sensitivity checks, dashboard predictions |

## Dashboard
From the project folder: `streamlit run dashboard/Overview.py`

## Key decisions
See the "Data and methods" page of the dashboard. In brief: day 1 is the first review; reliable data ends
2023-03-31; the label is top 10% of days 31–120 reviews within launch year; the split is chronological
with 120-day gaps; post-launch fields (helpful votes, price, average rating, image and video counts)
are excluded to prevent leakage.
