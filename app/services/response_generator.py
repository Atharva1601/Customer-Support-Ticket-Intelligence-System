from dotenv import load_dotenv

load_dotenv()

import os
from groq import Groq

LLM_ENABLED = os.getenv("LLM_ENABLED", "false").lower() == "true"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")

client = Groq(api_key=GROQ_API_KEY) if LLM_ENABLED else None


def generate_response(text, intent, priority):
    lower_text = text.lower()

    if any(
        p in lower_text
        for p in [
            "deducted twice",
            "charged twice",
            "double payment",
            "duplicate payment",
        ]
    ):
        return {
            "response": "It looks like you may have been charged more than once. Please do not retry the payment. Check your bank statement to confirm the transactions. If the issue persists, our support team will help resolve it.",
            "intent": intent,
            "priority": priority,
        }

    if intent == "PAYMENT_ISSUE" and any(
        p in lower_text for p in ["debited", "deducted", "charged but not received"]
    ):
        return {
            "response": "Your payment appears to have been processed but not reflected. Please avoid retrying immediately. Check your bank statement and wait for confirmation. If the issue continues, our support team will assist you.",
            "intent": intent,
            "priority": priority,
        }

    if intent == "ACCOUNT_ISSUE":
        return {
            "response": "We understand you're facing issues accessing your account. Please try resetting your password and ensure your credentials are correct. Avoid multiple failed login attempts. If the issue persists, our support team will assist you securely.",
            "intent": intent,
            "priority": priority,
        }

    if intent == "DELIVERY_ISSUE":
        return {
            "response": "We understand your concern regarding delivery. Please check your tracking details for the latest updates. If your order is significantly delayed, our support team will help investigate further.",
            "intent": intent,
            "priority": priority,
        }

    if intent == "ORDER_ISSUE":
        return {
            "response": "You're facing an issue with your order. Please review your order details before taking action. You can modify or cancel it from your orders section if needed.",
            "intent": intent,
            "priority": priority,
        }

    if intent == "SUPPORT_ISSUE":
        return {
            "response": "Our support team is here to help. Please provide more details about your issue so we can assist you effectively.",
            "intent": intent,
            "priority": priority,
        }

    if intent == "NO_ISSUE":
        return {
            "response": "We're glad everything is working well. Feel free to reach out if you need any assistance in the future.",
            "intent": intent,
            "priority": priority,
        }

    base_responses = {
        "PAYMENT_ISSUE": "We're sorry you're facing issues with your payment. Please check your payment method and ensure sufficient balance before trying again.",
        "DELIVERY_ISSUE": "We understand your concern regarding delivery. Please check your tracking details for updates.",
        "ACCOUNT_ISSUE": "It seems you're having trouble accessing your account. Please try resetting your password.",
        "ORDER_ISSUE": "You're facing an issue with your order. Please review your order details for available actions.",
        "PRODUCT_ISSUE": "We're sorry you're facing issues with the product. Please try basic troubleshooting steps.",
        "SUPPORT_ISSUE": "Our support team is here to help you.",
        "NO_ISSUE": "We're glad everything is working well.",
    }

    base_response = base_responses.get(
        intent, "We're here to help you with your issue."
    )

    if priority == "high":
        base_response = (
            "I'm really sorry you're experiencing this issue. I understand how frustrating this can be. "
            + base_response
            + " Our team will prioritize this for you."
        )

    if not LLM_ENABLED:
        return {"response": base_response, "intent": intent, "priority": priority}

    try:
        prompt = f"""
User message: {text}

Detected intent: {intent}
Priority level: {priority}

Base response:
{base_response}

Rewrite the response to be empathetic, clear, and safe.
Do NOT suggest retrying payment if the issue involves deductions or multiple charges.
Avoid harmful or misleading instructions.
Keep it concise, human-like, and helpful.
"""

        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=150,
        )

        enhanced_response = completion.choices[0].message.content.strip()

        return {"response": enhanced_response, "intent": intent, "priority": priority}

    except Exception:
        return {"response": base_response, "intent": intent, "priority": priority}
