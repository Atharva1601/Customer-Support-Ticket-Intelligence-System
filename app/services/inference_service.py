import torch
import pandas as pd
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from app.core.logging import log_prediction
from app.services.sentiment_service import get_sentiment

MODEL_PATH = "app/models/artifacts/intent_classifier"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

label_df = pd.read_csv(f"{MODEL_PATH}/label_mapping.csv")
id2label = dict(zip(label_df["label"], label_df["intent"]))


def predict_intent(text):
    lower_text = text.lower()

    sentiment = get_sentiment(text)

    gratitude_keywords = [
        "thanks",
        "thank you",
        "great",
        "awesome",
        "good service",
        "excellent",
        "resolved",
        "appreciate",
        "love",
        "perfect",
        "nice",
        "quick support",
        "helpful",
        "amazing",
        "successfully",
    ]

    strong_negative_keywords = [
        "worst",
        "terrible",
        "horrible",
        "frustrated",
        "very bad",
        "extremely bad",
        "angry",
        "again and again",
        "not working again",
        "fed up",
        "disappointed",
        "pathetic",
        "useless",
    ]

    def get_priority(sentiment, text):
        if sentiment == "negative" and any(
            word in text for word in strong_negative_keywords
        ):
            return "high"
        return "normal"

    if sentiment == "positive" and any(
        word in lower_text for word in gratitude_keywords
    ):
        log_prediction(
            {
                "text": text,
                "intent": "NO_ISSUE",
                "confidence": 1.0,
                "sentiment": sentiment,
                "priority": "normal",
            }
        )

        return {
            "intent": "NO_ISSUE",
            "confidence": 1.0,
            "sentiment": sentiment,
            "priority": "normal",
            "message": "No issue detected",
        }

    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, padding=True, max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)

    intent = id2label[pred.item()]
    conf = confidence.item()

    if intent == "SUPPORT_ISSUE":
        if any(
            word in lower_text for word in ["login", "password", "account", "locked"]
        ):
            final_intent = "ACCOUNT_ISSUE"
            final_conf = 0.9
            priority = get_priority(sentiment, lower_text)

            log_prediction(
                {
                    "text": text,
                    "intent": final_intent,
                    "confidence": final_conf,
                    "sentiment": sentiment,
                    "priority": priority,
                }
            )

            return {
                "intent": final_intent,
                "confidence": final_conf,
                "sentiment": sentiment,
                "priority": priority,
            }

        if any(word in lower_text for word in ["refund", "money", "payment"]):
            final_intent = "PAYMENT_ISSUE"
            final_conf = 0.9
            priority = get_priority(sentiment, lower_text)

            log_prediction(
                {
                    "text": text,
                    "intent": final_intent,
                    "confidence": final_conf,
                    "sentiment": sentiment,
                    "priority": priority,
                }
            )

            return {
                "intent": final_intent,
                "confidence": final_conf,
                "sentiment": sentiment,
                "priority": priority,
            }

        if any(
            word in lower_text
            for word in ["delivery", "late", "not delivered", "tracking"]
        ):
            final_intent = "DELIVERY_ISSUE"
            final_conf = 0.9
            priority = get_priority(sentiment, lower_text)

            log_prediction(
                {
                    "text": text,
                    "intent": final_intent,
                    "confidence": final_conf,
                    "sentiment": sentiment,
                    "priority": priority,
                }
            )

            return {
                "intent": final_intent,
                "confidence": final_conf,
                "sentiment": sentiment,
                "priority": priority,
            }

        if any(word in lower_text for word in ["cancel", "order"]):
            final_intent = "ORDER_ISSUE"
            final_conf = 0.9
            priority = get_priority(sentiment, lower_text)

            log_prediction(
                {
                    "text": text,
                    "intent": final_intent,
                    "confidence": final_conf,
                    "sentiment": sentiment,
                    "priority": priority,
                }
            )

            return {
                "intent": final_intent,
                "confidence": final_conf,
                "sentiment": sentiment,
                "priority": priority,
            }

    if conf < 0.85:
        if any(
            word in lower_text
            for word in [
                "login",
                "log in",
                "password",
                "account locked",
                "cant access account",
                "cannot access account",
            ]
        ):
            final_intent = "ACCOUNT_ISSUE"
            final_conf = 0.9
            priority = get_priority(sentiment, lower_text)

            log_prediction(
                {
                    "text": text,
                    "intent": final_intent,
                    "confidence": final_conf,
                    "sentiment": sentiment,
                    "priority": priority,
                }
            )

            return {
                "intent": final_intent,
                "confidence": final_conf,
                "sentiment": sentiment,
                "priority": priority,
            }

    final_intent = intent
    final_conf = round(conf, 4)
    priority = get_priority(sentiment, lower_text)

    log_prediction(
        {
            "text": text,
            "intent": final_intent,
            "confidence": final_conf,
            "sentiment": sentiment,
            "priority": priority,
        }
    )

    return {
        "intent": final_intent,
        "confidence": final_conf,
        "sentiment": sentiment,
        "priority": priority,
    }
