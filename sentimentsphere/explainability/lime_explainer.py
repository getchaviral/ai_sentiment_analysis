from __future__ import annotations

from functools import lru_cache
from typing import Callable, Dict, List

import numpy as np
from lime.lime_text import LimeTextExplainer


CLASS_NAMES = ["negative", "neutral", "positive"]


@lru_cache(maxsize=1)
def get_lime_explainer() -> LimeTextExplainer:
    return LimeTextExplainer(class_names=CLASS_NAMES)


def build_probability_function(sentiment_callable: Callable[[str], Dict[str, float]]):
    def predict_proba(texts: List[str]) -> np.ndarray:
        results = []
        for text in texts:
            scores = sentiment_callable(text)
            results.append(
                [
                    scores.get("negative", 0.0),
                    scores.get("neutral", 0.0),
                    scores.get("positive", 0.0),
                ]
            )
        return np.array(results, dtype=float)

    return predict_proba


def generate_explanation(
    text: str,
    sentiment_callable: Callable[[str], Dict[str, float]],
    top_labels: int = 1,
    num_features: int = 8,
    num_samples: int = 256,
) -> List[Dict[str, float]]:
    explainer = get_lime_explainer()
    predict_proba = build_probability_function(sentiment_callable)
    explanation = explainer.explain_instance(
        text_instance=text,
        classifier_fn=predict_proba,
        top_labels=top_labels,
        num_features=num_features,
        num_samples=num_samples,
    )

    explanation_items = explanation.as_list(label=explanation.top_labels[0])
    return [{"word": word, "weight": round(float(weight), 4)} for word, weight in explanation_items]
