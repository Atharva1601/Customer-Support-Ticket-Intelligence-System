import os
import json
from datetime import datetime

LOG_DIR = "logs"
LOG_FILE = "predictions.jsonl"
LOG_PATH = os.path.join(LOG_DIR, LOG_FILE)


def log_prediction(log_data):
    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR)

    log_data["timestamp"] = datetime.utcnow().isoformat()

    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_data) + "\n")
