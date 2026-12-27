import os
import time
import logging
import json
from threading import Lock
from fastapi import FastAPI, HTTPException

ROUTES = {"detector": ["detect","upscale","detector-status","detector-release"],
          "ocr": ["recognize","recognize-batch","ocr-status","ocr-release"],
          "paint": ["inpaint","warmup","paint-release"],
          "llm": ["verify-ocr", "translate","translator-status","translator-warmup","translator-release"]}
PORTS = {name: 8101 + i for i, name in enumerate(ROUTES)}
service = os.getenv("MANHWA_SERVICE")
app = FastAPI()
lock = Lock()
log = logging.getLogger("manhwa.api")
log.setLevel(logging.INFO)
log.propagate = False
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
log.addHandler(handler)


def redact(text):
    for key in ("OPENROUTER_API_KEY","HF_TOKEN"):
        if os.getenv(key):
            text = text.replace(os.environ[key],"***")
    return text


def summary(result):
    keys = ("device","devices","torch","fallback","paddle","method","model_size","loaded","released","invalid",
            "status","text","confidence","reason","model","provider","attempts","usage","vram_gib","reused")
    details = {k:result[k] for k in keys if k in result}
    for key in ("texts","bubbles"):
        if key in result:
            details[key] = len(result[key])
    if isinstance(result.get("items"),list):
        details["items"] = [{k:row[k] for k in ("id","text","confidence","translation") if k in row}
                            for row in result["items"] if isinstance(row,dict)]
    return redact(json.dumps(details,ensure_ascii=False,default=str))


@app.get("/health")
def health():
    return {"service": service, "pid": os.getpid()}


@app.post("/v1/{operation}")
def call(operation: str, data: dict):
    if operation not in ROUTES[service]:
        raise HTTPException(404)
    with lock:
        start = time.monotonic()
        ids = [row.get("id") for row in data.get("items") or [] if isinstance(row,dict)]
        label = redact(json.dumps(data.get("id") or ids or "-",ensure_ascii=False))
        log.info("INÍCIO %s id=%s",operation,label)
        try:
            if service=="llm" and (operation.startswith("translator-") or
                    (operation=="translate" and data.get("translator","openrouter")!="openrouter")):
                from .hymt import run
                result = run(operation,data)
            elif service == "llm":
                from .llm import run
                result = run(operation, data)
            elif service == "paint":
                from .paint import inpaint, warmup, release
                if operation == "paint-release":
                    result = release()
                elif operation == "warmup":
                    result = warmup(data.get("method","ideogram"))
                else:
                    result = inpaint(data)
            elif operation == "upscale":
                from .upscale import upscale
                result = upscale(data)
            elif service == "detector":
                from .detection import run
                result = run(operation,data)
            else:
                from .ocr_service import run
                result = run(operation,data)
            result["ms"] = round(1000 * (time.monotonic() - start))
            log.info("OK %s id=%s %dms %s",operation,label,result["ms"],summary(result))
            return result
        except Exception as exc:
            message = redact(str(exc))[:500]
            log.error("ERRO %s id=%s %dms %s: %s",operation,label,
                      1000*(time.monotonic()-start),type(exc).__name__,message)
            raise HTTPException(500, message) from None
