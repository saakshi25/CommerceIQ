import streamlit as st

st.set_page_config(page_title="CommerceIQ", page_icon="🎮", layout="wide")
st.title("CommerceIQ: Predicting product engagement from early reviews")
st.caption("Amazon Reviews 2023 · Video Games category · Use the menu on the left to explore each analysis.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews (after cleaning)", "4,570,969")
c2.metric("Products", "137,249")
c3.metric("Products modeled", "19,998")
c4.metric("Reliable data through", "March 2023")

st.subheader("Key findings")
st.markdown("""
- **Early review volume is the strongest signal.** Ranking products by their number of early
  reviews identifies most future high-engagement products.
- **Waiting longer helps.** Predictions improve significantly from 7 to 14 to 30 days.
- **Modest model gains.** A gradient boosting model with product type beats the count baseline
  (PR-AUC 0.514 vs 0.471), mainly below the very top of the ranking.
- **Early ratings are slightly optimistic.** Ratings fall by about 0.11 stars after the first month;
  products starting near 5 stars lose about half a star.
- **Review text adds little.** Sentiment and topics don't improve predictions, but they reveal that
  games and consoles attract far more engagement than accessories.
- **Forecasting:** exponential smoothing is best for 1–3 months ahead; a simple naive forecast is
  hard to beat for the next week or two.
""")
