"""MyTravelHelper: sentiment, topics, intent and entities for travel text, all local models."""
import pandas as pd
import streamlit as st

import nlp_models as nm

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")
st.title("🧳 MyTravelHelper")
st.caption("Free, local Hugging Face models — no API key, no account credits used.")

SAMPLE_REVIEW = (
    "The room was spacious and very clean, but the price was way too high for what we got. "
    "Breakfast was delicious and the staff at the front desk were friendly and quick to help."
)
SAMPLE_REQUEST = "Can you help me book a flight to Da Nang next weekend and suggest a cheap hotel near the beach?"

tab_review, tab_request = st.tabs(["📝 Analyze a travel review", "💬 Analyze a travel request"])

with tab_review:
    text = st.text_area("Paste a travel review", value=SAMPLE_REVIEW, height=140, key="review_text")
    if st.button("Analyze review", type="primary"):
        if not text.strip():
            st.warning("Enter some text first.")
        else:
            with st.spinner("Running sentiment and topic models…"):
                overall = nm.analyze_overall_sentiment(text)
                aspects = nm.analyze_aspect_sentiment(text)
                topics = nm.detect_topics(text)

            st.subheader("Overall sentiment")
            st.metric(overall["label"], f"{overall['score']:.0%} confidence")

            st.subheader("Aspect-based sentiment")
            rows = []
            for aspect, r in aspects.items():
                rows.append({
                    "Aspect": aspect.title(),
                    "Mentioned": "Yes" if r["mentioned"] else "No",
                    "Sentiment": r.get("label", "—"),
                    "Confidence": f"{r['score']:.0%}" if r["mentioned"] else "—",
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

            st.subheader("Topics mentioned")
            if topics:
                st.dataframe(pd.DataFrame(topics), hide_index=True, use_container_width=True)
            else:
                st.info("No topic passed the confidence threshold.")

with tab_request:
    req = st.text_area("Paste a travel request", value=SAMPLE_REQUEST, height=100, key="request_text")
    if st.button("Analyze request", type="primary"):
        if not req.strip():
            st.warning("Enter some text first.")
        else:
            with st.spinner("Classifying intent and extracting entities…"):
                intent = nm.classify_intent(req)
                entities = nm.extract_entities(req)

            st.subheader("Intent")
            st.metric(intent["intent"], f"{intent['score']:.0%} confidence")

            st.subheader("Entities")
            if entities:
                st.dataframe(pd.DataFrame(entities), hide_index=True, use_container_width=True)
            else:
                st.info("No named entities found.")