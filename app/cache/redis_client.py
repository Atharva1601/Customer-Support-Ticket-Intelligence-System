import redis
import json
import os

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
redis_client = redis.Redis(host="redis", port=6379, decode_responses=True)


def get_cache(key):
    try:
        value = redis_client.get(key)
        if value:
            return json.loads(value)
        return None
    except:
        return None


def set_cache(key, value, ttl=3600):
    try:
        redis_client.setex(key, ttl, json.dumps(value))
    except:
        pass
