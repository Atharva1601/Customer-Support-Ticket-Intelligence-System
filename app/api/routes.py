from fastapi.routing import APIRouter
from app.services.inference_service import predict_intent
from app.services.response_generator import generate_response
from app.cache.redis_client import get_cache, set_cache
from app.services.routing_services import map_intent_to_department
from starlette.concurrency import run_in_threadpool
import hashlib

router = APIRouter()


def generate_key(text):
    return hashlib.md5(text.encode()).hexdigest()


@router.post("/predict")
async def predict(data: dict):
    text = data.get("text", "")
    key = generate_key(text)

    cached = get_cache(key)
    if cached:
        return cached

    result = await run_in_threadpool(predict_intent, text)

    response_data = await run_in_threadpool(
        generate_response, text, result["intent"], result["priority"]
    )

    department = map_intent_to_department(result["intent"])

    final_output = {
        "intent": result["intent"],
        "confidence": result["confidence"],
        "sentiment": result["sentiment"],
        "priority": result["priority"],
        "department": department,
        "response": response_data["response"],
    }

    if (
        final_output["confidence"] >= 0.85
        and final_output["priority"] == "normal"
        and len(text) >= 8
    ):
        set_cache(key, final_output)

    return final_output
