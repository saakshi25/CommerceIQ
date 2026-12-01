import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

P = Path("data/processed")
st.set_page_config(page_title="Prediction", page_icon="🎮", layout="wide")
st.title("Predicting high-engagement products")
st.markdown("A product is **high-engagement** if its review count in days 31–120 is in the top 10% "
            "of products launched in the same year. Models use only the first 30 days of reviews. "
            "**PR-AUC** summarizes ranking quality; **P@K** is the share of truly high-engagement "
            "products among the top K picks.")

def load_csv(name):
    f = P / name
    return pd.read_csv(f) if f.exists() else None

st.header("1. Main results (test set, 2022 products)")
for name, caption in [("results_test_30d_main.csv", "Models vs the early-review-count baseline"),
                      ("results_text_models_test.csv", "Adding product type and review text")]:
    df = load_csv(name)
    if df is not None:
        st.caption(caption)
        st.dataframe(df, hide_index=True)

st.header("2. How early does prediction become reliable?")
win = load_csv("results_test_windows_common_main.csv")
if win is not None:
    fig = px.line(win, x="window", y="PR_AUC", color="model", markers=True,
                  labels={"window": "Days of early reviews", "PR_AUC": "PR-AUC (test)"})
    fig.update_xaxes(tickvals=[7, 14, 30])
    st.plotly_chart(fig)
    st.caption("Same 755 test products at every window, so differences reflect only the extra days of information.")

st.header("3. What drives the predictions?")
imp_file = P / "shap_importance_30d_main.csv"
if imp_file.exists():
    imp = pd.read_csv(imp_file, index_col=0).iloc[:, 0].sort_values()
    fig = px.bar(x=imp.values, y=imp.index, orientation="h",
                 labels={"x": "Mean |SHAP value|", "y": ""})
    st.plotly_chart(fig)
img = P / "shap_summary_30d_main.png"
if img.exists():
    with st.expander("Show full SHAP summary plot"):
        st.image(str(img))

st.header("4. Try it: which products would you promote?")
pred = pd.read_parquet(P / "predictions_test_30d.parquet")
method = st.radio("Rank products by", ["Model (gradient boosting + product type)",
                                       "Early review count"], horizontal=True)
k = st.slider("Number of products to promote (K)", 10, 300, 100, step=10)
score = pred.pred_prob if method.startswith("Model") else pred.n_reviews
top = pred.assign(score=score).sort_values("score", ascending=False).head(k)

c1, c2 = st.columns(2)
c1.metric(f"Precision at {k}", f"{top.high_engagement.mean():.0%}")
c2.metric("Random picking would give", f"{pred.high_engagement.mean():.0%}")
st.dataframe(top[["title", "product_type", "n_reviews", "rating_mean", "pred_prob", "high_engagement"]]
             .round({"rating_mean": 2, "pred_prob": 3})
             .rename(columns={"n_reviews": "early reviews", "rating_mean": "early rating",
                              "pred_prob": "model score", "high_engagement": "actually high?"}),
             hide_index=True)

st.header("5. Sensitivity checks")
sens = load_csv("results_sensitivity.csv")
if sens is not None:
    st.dataframe(sens[["variant", "model", "P@100", "PR_AUC", "gain vs baseline 95% CI"]], hide_index=True)
