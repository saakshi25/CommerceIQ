import streamlit as st

st.set_page_config(page_title="Data and methods", page_icon="🎮", layout="wide")
st.title("Data and methods")

st.header("Data")
st.markdown("""
- **Source:** Amazon Reviews 2023 (McAuley Lab, UC San Diego), Video Games category: review and product metadata files.
- **Cleaning:** exact duplicate reviews and records missing a product ID, rating or timestamp were removed,
  leaving **4,570,969 reviews** of **137,249 products** (1998 to September 2023).
- **Reliable data end:** monthly review volume collapses after March 2023, so **2023-03-31** is treated as the end of the data.
""")

st.header("Key design decisions")
st.markdown("""
| Decision | Choice | Reason |
|---|---|---|
| Start date (day 1) | First review | "Date First Available" precedes the first review by a median of 208 days; only 7.8% fall within 30 days |
| Eligible products | ≥3 reviews in first 30 days, full outcome window in data | Matches the proposal; 19,998 products |
| Outcome | Reviews in days 31–120 | Engagement measured by review volume (no sales data) |
| Label | Top 10% **within launch year** | A fixed cutoff drops to ~3% positives for recent years as review volume per product falls |
| Split | Chronological, with 120-day gaps | Train ≤ Aug 2020 (15,805), validation Jan–Aug 2021 (1,886), test 2022 (2,307) |
| Excluded features | Helpful votes, current price, average rating, image and video counts | Recorded in 2023, after launch (≈49% of videos are customer uploads) |
| Evaluation | Precision at K and PR-AUC, bootstrap 95% CIs | High-engagement products are a 10% minority |
""")

st.header("Methods")
st.markdown("""
- **Prediction:** early-review-count baseline vs penalized logistic regression, random forest and gradient boosting;
  tuned on validation, evaluated once on test; SHAP for explanation; sensitivity checks on label, threshold,
  minimum reviews and start date.
- **Rating stability:** Wilcoxon signed-rank test (first 30 days vs days 31–365), rank-biserial effect size,
  bootstrap CI, OLS regression with robust (HC3) errors.
- **Forecasting:** weekly category volume (July 2014 to March 2023); ETS and ARIMA with Fourier seasonality
  vs naive and seasonal naive; 23 rolling origins, 13-week horizon.
- **Text:** VADER sentiment, TF-IDF distinctive terms, LDA (12 topics, fitted on training reviews),
  product type from listing categories; tested as extra model features.
""")

st.header("Limitations")
st.markdown("""
- Review volume is a proxy for engagement, not sales.
- All findings are associations, not causal effects.
- Results cover one category; generalization to others is untested.
- Validation and test sets contain only a few hundred positives, so small differences are uncertain.
""")
