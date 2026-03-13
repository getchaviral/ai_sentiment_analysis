from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from wordcloud import WordCloud

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sentimentsphere.utils.preprocessing import clean_text, tokens_for_wordcloud


API_BASE_URL = os.getenv("SENTIMENTSPHERE_API_URL", "http://localhost:8000")
API_TIMEOUT_SECONDS = int(os.getenv("SENTIMENTSPHERE_API_TIMEOUT", "300"))


def call_predict_api(text: str) -> Dict[str, object]:
    response = requests.post(
        f"{API_BASE_URL}/predict",
        json={"text": text},
        timeout=API_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def render_wordcloud(tokens: List[str]):
    if not tokens:
        st.info("Word cloud needs more words after preprocessing.")
        return

    wordcloud = WordCloud(
        width=900,
        height=400,
        background_color="white",
        colormap="viridis",
    ).generate(" ".join(tokens))
    st.image(wordcloud.to_array(), use_container_width=True)


def render_explanation(explanations: List[Dict[str, object]]):
    if not explanations:
        st.info("No explanation available.")
        return

    explanation_df = pd.DataFrame(explanations)
    explanation_df = explanation_df.sort_values("weight", ascending=True)
    fig = px.bar(
        explanation_df,
        x="weight",
        y="word",
        orientation="h",
        title="LIME Word Importance",
        color="weight",
        color_continuous_scale="RdYlGn",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_confidence_scores(confidence_scores: Dict[str, Dict[str, float]]):
    sentiment_df = pd.DataFrame(
        list(confidence_scores["sentiment"].items()),
        columns=["label", "score"],
    )
    emotion_df = pd.DataFrame(
        list(confidence_scores["emotion"].items()),
        columns=["label", "score"],
    )

    pie_chart = px.pie(
        sentiment_df,
        names="label",
        values="score",
        title="Sentiment Distribution",
    )
    st.plotly_chart(pie_chart, use_container_width=True)

    emotion_chart = px.bar(
        emotion_df,
        x="label",
        y="score",
        title="Emotion Frequency",
        color="score",
        color_continuous_scale="Blues",
    )
    st.plotly_chart(emotion_chart, use_container_width=True)


def main():
    st.set_page_config(page_title="SentimentSphere", page_icon="SS", layout="wide")
    st.title("SentimentSphere")
    st.caption("Real-time sentiment and emotion analysis with explainable AI.")

    default_text = (
        "I was nervous about the launch, but the team delivered an incredible product "
        "and the customer feedback has been fantastic."
    )
    user_text = st.text_area("Enter text", value=default_text, height=180)

    if "history" not in st.session_state:
        st.session_state.history = []

    if st.button("Analyze", type="primary"):
        cleaned_text = clean_text(user_text)
        if not cleaned_text:
            st.error("Input is empty after preprocessing.")
            return

        try:
            result = call_predict_api(user_text)
        except requests.RequestException as exc:
            st.error(f"API request failed: {exc}")
            return

        st.session_state.history.append(result["sentiment"])

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Sentiment")
            st.metric("Predicted sentiment", result["sentiment"].title())
        with col2:
            st.subheader("Emotions")
            st.write(", ".join(label.title() for label in result["emotion"]))

        st.subheader("Confidence Scores")
        render_confidence_scores(result["confidence_scores"])

        st.subheader("Word Importance")
        render_explanation(result["explanation_words"])

        st.subheader("Word Cloud")
        render_wordcloud(tokens_for_wordcloud(user_text))

    if st.session_state.history:
        history_counts = Counter(st.session_state.history)
        history_df = pd.DataFrame(
            list(history_counts.items()),
            columns=["sentiment", "count"],
        )
        history_fig = px.pie(
            history_df,
            names="sentiment",
            values="count",
            title="Session Sentiment History",
        )
        st.plotly_chart(history_fig, use_container_width=True)


if __name__ == "__main__":
    main()
