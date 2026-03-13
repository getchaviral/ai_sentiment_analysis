from __future__ import annotations

from typing import Dict, List

from sentimentsphere.backend.models import (
    get_inference_assets,
    normalize_emotion_scores,
    normalize_sentiment_scores,
    unwrap_pipeline_scores,
)
from sentimentsphere.explainability.lime_explainer import generate_explanation
from sentimentsphere.utils.preprocessing import clean_text


def _predict_sentiment_scores(text: str) -> Dict[str, float]:
    assets = get_inference_assets()
    raw = unwrap_pipeline_scores(assets.sentiment_pipeline(text))
    return normalize_sentiment_scores(raw)


def _predict_emotion_scores(text: str) -> Dict[str, float]:
    assets = get_inference_assets()
    raw = unwrap_pipeline_scores(assets.emotion_pipeline(text))
    return normalize_emotion_scores(raw)


def infer_text(text: str) -> Dict[str, object]:
    cleaned_text = clean_text(text)
    if not cleaned_text:
        raise ValueError("Text is empty after preprocessing.")

    sentiment_scores = _predict_sentiment_scores(cleaned_text)
    emotion_scores = _predict_emotion_scores(cleaned_text)

    sentiment = max(sentiment_scores, key=sentiment_scores.get)
    ranked_emotions = sorted(
        emotion_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    top_emotions = [label for label, score in ranked_emotions if score > 0.1][:3]
    if not top_emotions:
        top_emotions = [ranked_emotions[0][0]]

    explanation = generate_explanation(cleaned_text, _predict_sentiment_scores)

    return {
        "cleaned_text": cleaned_text,
        "sentiment": sentiment,
        "emotion": top_emotions,
        "confidence_scores": {
            "sentiment": sentiment_scores,
            "emotion": emotion_scores,
        },
        "explanation_words": explanation,
    }


def infer_many(texts: List[str]) -> List[Dict[str, object]]:
    return [infer_text(text) for text in texts]
