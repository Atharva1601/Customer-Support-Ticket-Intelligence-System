import torch
from transformers import pipeline

device = 0 if torch.cuda.is_available() else -1

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=device,
)


def get_sentiment(text):
    result = sentiment_pipeline(text)[0]
    return "negative" if result["label"] == "NEGATIVE" else "positive"
