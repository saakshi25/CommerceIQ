import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

P = Path("data/processed")
st.set_page_config(page_title="Rating stability", page_icon="🎮", layout="wide")
st.title("Do early ratings reflect later satisfaction?")
st.markdown("Each product's average rating in its **first 30 days** is compared with its average in "
            "**days 31–365**, for products with at least 3 reviews in each period and a complete "
            "first year of data (through March 2023).")

rp = pd.read_parquet(P / "rating_periods.parquet").query("n_early >= 3 and n_later >= 3").copy()
rp["change"] = rp.rating_later - rp.rating_early
s = pd.read_csv(P / "results_rating_stability.csv").iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Products", f"{int(s.n_products):,}")
c2.metric("Average change", f"{s.mean_change:+.2f} stars")
c3.metric("Declined / improved", f"{s.share_declined:.0%} / {s.share_improved:.0%}")
c4.metric("Effect size (rank-biserial r)", f"{s.rank_biserial_r:.2f}")
st.caption(f"Wilcoxon signed-rank test: p < 0.001. 95% confidence interval for the average change: "
           f"{s.mean_change_95CI} stars.")

st.header("1. How much do ratings change?")
fig = px.histogram(rp.change.clip(-3, 3), nbins=60,
                   labels={"value": "Later rating − early rating (stars, clipped at ±3)"})
fig.add_vline(x=0, line_color="grey")
fig.add_vline(x=rp.change.mean(), line_color="orange", annotation_text=f"mean {rp.change.mean():+.2f}")
fig.update_layout(showlegend=False, yaxis_title="Number of products")
st.plotly_chart(fig)

st.header("2. High early ratings tend to fall, low ones tend to rise")
bins = pd.cut(rp.rating_early, [1, 2, 3, 3.5, 4, 4.5, 5.01], right=False)
binned = rp.groupby(bins, observed=True).change.agg(["mean", "count"]).reset_index()
binned["rating_early"] = binned.rating_early.astype(str)
fig = px.bar(binned, x="rating_early", y="mean", hover_data=["count"],
             labels={"rating_early": "Early rating (first 30 days)", "mean": "Average change (stars)"})
st.plotly_chart(fig)
st.caption("Largely regression to the mean: early ratings based on few reviews are noisy, so extreme "
           "values move back toward the typical rating over time.")

st.header("3. Explore: pick an early-rating range")
lo, hi = st.slider("Early rating range", 1.0, 5.0, (4.5, 5.0), step=0.1)
sub = rp[(rp.rating_early >= lo) & (rp.rating_early <= hi)]
if len(sub) == 0:
    st.warning("No products in this range.")
else:
    d1, d2, d3 = st.columns(3)
    d1.metric("Products in range", f"{len(sub):,}")
    d2.metric("Average change", f"{sub.change.mean():+.2f} stars")
    d3.metric("Share that declined", f"{(sub.change < 0).mean():.0%}")
    fig = px.histogram(sub.change.clip(-3, 3), nbins=40,
                       labels={"value": "Later rating − early rating (stars)"})
    fig.update_layout(showlegend=False, yaxis_title="Number of products")
    st.plotly_chart(fig)

st.header("4. Which products decline more? (regression)")
reg = pd.read_csv(P / "results_rating_regression.csv", index_col=0)
st.dataframe(reg)
st.caption("Outcome: change in average rating. Negative coefficients mean larger declines. "
           "Robust (HC3) confidence intervals. The intercept has no direct meaning because launch year is not centered.")
