from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


LOGGER = logging.getLogger(__name__)


DEFAULT_TOKENIZER = os.getenv("DISTILBERT_TOKENIZER_NAME", "distilbert-base-uncased")
DEFAULT_SENTIMENT_MODEL = os.getenv(
    "SENTIMENT_MODEL_NAME",
    "distilbert-base-uncased-finetuned-sst-2-english",
)
DEFAULT_EMOTION_MODEL = os.getenv(
    "EMOTION_MODEL_NAME",
    "bhadresh-savani/distilbert-base-uncased-emotion",
)
DEVICE = 0 if torch.cuda.is_available() else -1

SENTIMENT_LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "positive",
    "NEGATIVE": "negative",
    "POSITIVE": "positive",
    "NEUTRAL": "neutral",
}

EMOTION_ALLOWED = {"joy", "sadness", "anger", "fear", "surprise", "love"}
EMOTION_NORMALIZATION = {
    "sadness": "sadness",
    "joy": "joy",
    "love": "joy",
    "anger": "anger",
    "fear": "fear",
    "surprise": "surprise",
}


@dataclass
class InferenceAssets:
    tokenizer_name: str
    sentiment_model_name: str
    emotion_model_name: str
    sentiment_pipeline: object
    emotion_pipeline: object


def _build_text_classifier(model_name: str, tokenizer_name: str):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return pipeline(
        task="text-classification",
        model=model,
        tokenizer=tokenizer,
        top_k=None,
        device=DEVICE,
    )


@lru_cache(maxsize=1)
def get_inference_assets() -> InferenceAssets:
    LOGGER.info("Loading sentiment model: %s", DEFAULT_SENTIMENT_MODEL)
    sentiment_pipe = _build_text_classifier(DEFAULT_SENTIMENT_MODEL, DEFAULT_TOKENIZER)

    LOGGER.info("Loading emotion model: %s", DEFAULT_EMOTION_MODEL)
    emotion_pipe = _build_text_classifier(DEFAULT_EMOTION_MODEL, DEFAULT_TOKENIZER)

    return InferenceAssets(
        tokenizer_name=DEFAULT_TOKENIZER,
        sentiment_model_name=DEFAULT_SENTIMENT_MODEL,
        emotion_model_name=DEFAULT_EMOTION_MODEL,
        sentiment_pipeline=sentiment_pipe,
        emotion_pipeline=emotion_pipe,
    )


def normalize_sentiment_scores(raw_scores: List[Dict[str, float]]) -> Dict[str, float]:
    normalized: Dict[str, float] = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}

    for item in raw_scores:
        raw_label = str(item["label"]).upper()
        label = SENTIMENT_LABEL_MAP.get(raw_label, item["label"].lower())
        if label in normalized:
            normalized[label] = round(float(item["score"]), 4)

    if normalized["neutral"] == 0.0:
        positive = normalized["positive"]
        negative = normalized["negative"]
        margin = abs(positive - negative)
        neutral = max(0.0, round(1.0 - (positive + negative), 4))
        if neutral == 0.0 and margin < 0.2:
            neutral = round(max(0.0, 1.0 - margin), 4)
        normalized["neutral"] = min(1.0, neutral)

    return normalized


def normalize_emotion_scores(raw_scores: List[Dict[str, float]]) -> Dict[str, float]:
    normalized = {"joy": 0.0, "sadness": 0.0, "anger": 0.0, "fear": 0.0, "surprise": 0.0}
    for item in raw_scores:
        raw_label = str(item["label"]).lower()
        if raw_label not in EMOTION_ALLOWED:
            continue
        label = EMOTION_NORMALIZATION.get(raw_label)
        if label:
            normalized[label] = max(normalized[label], round(float(item["score"]), 4))
    return normalized


def unwrap_pipeline_scores(result) -> List[Dict[str, float]]:
    """Normalize transformer pipeline outputs across versions."""
    if isinstance(result, list) and result and isinstance(result[0], dict):
        return result
    if isinstance(result, list) and result and isinstance(result[0], list):
        return result[0]
    raise ValueError(f"Unexpected pipeline output format: {type(result)!r}")
