import os
import time
import logging
from threading import Lock
from fastapi import FastAPI, HTTPException

ROUTES = {"detector": ["detect"], "ocr": ["recognize"], "paint": ["inpaint"],
          "llm": ["verify-detection", "verify-ocr", "translate"]}
PORTS = {name: 8101 + i for i, name in enumerate(ROUTES)}
service = os.getenv("MANHWA_SERVICE")
app = FastAPI()
lock = Lock()


@app.get("/health")
def health():
    return {"service": service, "pid": os.getpid()}


@app.post("/v1/{operation}")
def call(operation: str, data: dict):
    if operation not in ROUTES[service]:
        raise HTTPException(404)
    with lock:
        start = time.monotonic()
        try:
            if service == "llm":
                from .llm import run
                result = run(operation, data)
            elif service == "paint":
                from .paint import inpaint
                result = inpaint(data)
            else:
                from .vision import detect, recognize
                result = (detect if service == "detector" else recognize)(data)
            result["ms"] = round(1000 * (time.monotonic() - start))
            return result
        except Exception as exc:
            message = str(exc)[:500]
            for key in ("OPENROUTER_API_KEY", "HF_TOKEN"):
                if os.getenv(key):
                    message = message.replace(os.environ[key], "***")
            logging.error("%s: %s", operation, message)
            raise HTTPException(500, message) from None
