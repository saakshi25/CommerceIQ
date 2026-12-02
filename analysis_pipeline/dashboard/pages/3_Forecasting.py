import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

P = Path("data/processed")
st.set_page_config(page_title="Forecasting", page_icon="🎮", layout="wide")
st.title("Forecasting weekly review volume")
st.markdown("Weekly Video Games review counts, forecast up to 13 weeks ahead with **exponential smoothing (ETS)** "
            "and **ARIMA**, compared with **naive** (next week = this week) and **seasonal naive** "
            "(next week = same week last year). Models use data from July 2014 onward.")

weekly = pd.read_parquet(P / "weekly_reviews.parquet").reset_index()
errors = pd.read_parquet(P / "forecast_errors.parquet")
errors["week"] = errors.origin + pd.to_timedelta(errors.horizon * 7, unit="D")

st.header("1. The weekly series")
fig = px.line(weekly, x="week_start", y="n_reviews",
              labels={"week_start": "", "n_reviews": "Reviews per week"})
fig.add_vrect(x0="2012-01-02", x1="2014-07-07", fillcolor="grey", opacity=0.15, line_width=0,
              annotation_text="not used for modeling", annotation_position="top left")
st.plotly_chart(fig)
st.caption("Strong holiday peaks every December–January. Data after March 2023 is incomplete and was excluded.")

st.header("2. Rolling evaluation results")
res = pd.read_csv(P / "results_forecasting.csv")
st.dataframe(res.rename(columns={"horizon_group": "horizon", "MAPE": "MAPE (%)"}), hide_index=True)
st.caption("23 forecast origins every 4 weeks, March 2021 to December 2022. 'MAE vs seasonal naive' below 1 "
           "means better than seasonal naive. Bootstrap over origins: ETS is reliably better than seasonal naive "
           "at all horizons and than naive at 5–13 weeks; ETS and ARIMA are not significantly different.")

by_h = (errors.groupby(["horizon", "method"]).ape.mean() * 100).reset_index()
fig = px.line(by_h, x="horizon", y="ape", color="method", markers=True,
              labels={"horizon": "Weeks ahead", "ape": "Mean absolute percentage error (%)"})
st.plotly_chart(fig)

st.header("3. Explore: forecasts from one starting point")
origins = sorted(errors.origin.unique())
pick = st.selectbox("Forecast made on", origins, index=len(origins) - 4,
                    format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y"))
fc = errors[errors.origin == pick]
context = weekly[(weekly.week_start > pd.Timestamp(pick) - pd.Timedelta(weeks=26)) &
                 (weekly.week_start <= fc.week.max())]

fig = go.Figure()
fig.add_trace(go.Scatter(x=context.week_start, y=context.n_reviews, name="Actual",
                         line=dict(color="white", width=3)))
for m, g in fc.groupby("method"):
    fig.add_trace(go.Scatter(x=g.week, y=g.forecast, name=m, mode="lines+markers"))
fig.add_vline(x=pd.Timestamp(pick), line_dash="dash", line_color="grey")
fig.update_layout(yaxis_title="Reviews per week")
st.plotly_chart(fig)

mae = fc.groupby("method").abs_err.mean().sort_values().round(0)
st.caption("Average error for this starting point (reviews per week): " +
           ", ".join(f"{m} {v:,.0f}" for m, v in mae.items()))
