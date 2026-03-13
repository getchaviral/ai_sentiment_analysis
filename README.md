# SentimentSphere

SentimentSphere is a real-time AI application for sentiment and emotion analysis on text using FastAPI, Streamlit, Hugging Face Transformers, PyTorch, and LIME.

## Structure

```text
sentimentsphere/
    backend/
        app.py
        inference.py
        models.py
    explainability/
        lime_explainer.py
    frontend/
        dashboard.py
    utils/
        preprocessing.py
```

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn sentimentsphere.backend.app:app --reload
```

Start the dashboard:

```bash
streamlit run sentimentsphere/frontend/dashboard.py
```

## Model Configuration

The tokenizer and models are configurable with environment variables:

- `DISTILBERT_TOKENIZER_NAME`
- `SENTIMENT_MODEL_NAME`
- `EMOTION_MODEL_NAME`
- `SENTIMENTSPHERE_API_URL`
- `SENTIMENTSPHERE_API_TIMEOUT`

Default values:

- Tokenizer: `distilbert-base-uncased`
- Sentiment model: `distilbert-base-uncased-finetuned-sst-2-english`
- Emotion model: `bhadresh-savani/distilbert-base-uncased-emotion`
- Dashboard API timeout: `300`

Note: plain `distilbert-base-uncased` is a base encoder, not a ready-to-serve sentiment classifier. The project keeps the DistilBERT tokenizer family and uses a finetuned DistilBERT sentiment checkpoint by default so inference works out of the box.

## Performance note

LIME explanations are computationally expensive on CPU. This project uses a reduced sample count to keep response times practical, but the first prediction can still be slower while models warm up or download.
