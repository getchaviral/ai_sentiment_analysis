from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sentimentsphere.backend.inference import infer_text
from sentimentsphere.backend.models import get_inference_assets


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to analyze")


class ExplanationWord(BaseModel):
    word: str
    weight: float


class ConfidenceScores(BaseModel):
    sentiment: Dict[str, float]
    emotion: Dict[str, float]


class PredictResponse(BaseModel):
    sentiment: str
    emotion: List[str]
    confidence_scores: ConfidenceScores
    explanation_words: List[ExplanationWord]


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_inference_assets()
    yield


app = FastAPI(
    title="SentimentSphere API",
    version="1.0.0",
    description="Real-time sentiment and emotion analysis with explainability.",
    lifespan=lifespan,
)


@app.get("/health")
def healthcheck() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        result = infer_text(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return PredictResponse(
        sentiment=result["sentiment"],
        emotion=result["emotion"],
        confidence_scores=result["confidence_scores"],
        explanation_words=result["explanation_words"],
    )
