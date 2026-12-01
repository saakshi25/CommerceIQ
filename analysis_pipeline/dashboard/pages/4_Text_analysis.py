import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

P = Path("data/processed")
st.set_page_config(page_title="Text analysis", page_icon="🎮", layout="wide")
st.title("What early reviewers say")
st.markdown("Text of the **260,545 reviews** posted in each product's first 30 days, analyzed with "
            "**VADER** sentiment, **TF-IDF** distinctive terms and **LDA** topics.")

lab = pd.read_parquet(P / "modeling_labeled.parquet", columns=["parent_asin", "split", "high_engagement"])
pt = pd.read_parquet(P / "features_product_type.parquet")[["parent_asin", "product_type"]]
tp = pd.read_parquet(P / "features_topics_30d.parquet")
sent = pd.read_parquet(P / "early_reviews_sentiment.parquet", columns=["rating", "compound"])

st.header("1. Does text sentiment match the stars?")
by_star = sent.groupby("rating").compound.mean().reset_index()
fig = px.bar(by_star, x="rating", y="compound",
             labels={"rating": "Star rating", "compound": "Average VADER sentiment (−1 to +1)"})
st.plotly_chart(fig)
st.caption("Sentiment rises with the stars, but 1-star reviews are only mildly negative on average "
           "(gameplay words like 'kill' or 'die' confuse VADER), and 4- and 5-star reviews read almost the same.")

st.header("2. Praise, complaints, and what high-engagement products are about")
terms = pd.read_csv(P / "results_tfidf_terms.csv")
st.dataframe(terms, hide_index=True)
st.caption("Most distinctive TF-IDF terms for each group. High-engagement products are mostly games "
           "(multiplayer, campaign, story); other products are mostly accessories (case, keyboard, headset).")

st.header("3. Topics in early reviews (LDA, 12 topics)")
TOPICS = {
    "t00_enjoyment": ("General enjoyment and value", "fun, great, love, worth, best"),
    "t01_tech_problems": ("Technical problems and complaints", "ea, issues, bugs, save, problems, money"),
    "t02_sports_racing": ("Sports and racing, online modes", "players, team, cars, racing, online"),
    "t03_story_graphics": ("Story and graphics", "story, graphics, gameplay, series"),
    "t04_keyboards_mixed": ("Keyboards and lighting (mixed)", "keyboard, color, battery, keys"),
    "t05_review_talk": ("Commentary on reviews and opinions", "people, reviews, say, amazon"),
    "t06_gameplay": ("Gameplay mechanics", "enemies, weapons, missions, level"),
    "t07_accessory_quality": ("Accessory quality", "case, headset, sound, quality, price"),
    "t08_consoles": ("Consoles and platforms", "xbox, ps4, 360, ps3, kinect"),
    "t09_rpg_handheld": ("RPGs and handheld editions", "pokemon, 3ds, quests, dragon, edition"),
    "t10_nintendo_controllers": ("Nintendo and controllers", "wii, mario, zelda, buttons, stick"),
    "t11_multiplayer": ("Multiplayer blockbusters", "multiplayer, campaign, halo"),
}
st.dataframe(pd.DataFrame([(v[0], v[1]) for v in TOPICS.values()], columns=["Topic", "Key words"]),
             hide_index=True)

compare = st.radio("Compare average topic share by", ["Engagement", "Product type"], horizontal=True)
df = tp.merge(lab, on="parent_asin").merge(pt, on="parent_asin")
df = df[df.split == "train"]
if compare == "Engagement":
    df["group"] = df.high_engagement.map({1: "High-engagement", 0: "Other"})
else:
    df["group"] = df.product_type
shares = df.groupby("group")[list(TOPICS)].mean().reset_index().melt(id_vars="group", var_name="topic",
                                                                       value_name="share")
shares["topic"] = shares.topic.map(lambda t: TOPICS[t][0])
fig = px.bar(shares, x="share", y="topic", color="group", barmode="group", orientation="h",
             labels={"share": "Average topic share", "topic": ""}, height=600)
st.plotly_chart(fig)
st.caption("Training products only.")

st.header("4. Product type and engagement")
rate = (pt.merge(lab, on="parent_asin").query("split == 'train'")
          .groupby("product_type").high_engagement.mean().mul(100).sort_values().reset_index())
fig = px.bar(rate, x="high_engagement", y="product_type", orientation="h",
             labels={"high_engagement": "% high-engagement (training products)", "product_type": ""})
st.plotly_chart(fig)

st.header("5. Does text improve prediction?")
res = pd.read_csv(P / "results_text_models_test.csv")
st.dataframe(res, hide_index=True)
st.markdown("- **Sentiment and topics:** no reliable improvement over the base model.\n"
            "- **Product type:** a small but reliable gain (about +0.02 PR-AUC).\n"
            "- The model with product type reliably beats the early-review-count baseline "
            "(PR-AUC gain +0.011 to +0.074), mainly below the very top of the ranking.")
