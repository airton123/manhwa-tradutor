"""Detectores selecionáveis. A GPU do Colab fica reservada ao Ideogram."""
from functools import lru_cache
from .vision import detect as rtdetr
from .paint import _decode_png_base64


@lru_cache(maxsize=1)
def segmenter():
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    path = hf_hub_download("midgramr/speech-bubble-seg-manhwa-v2",
                           "speech-bubble-seg-manhwa-v2.pt")
    return YOLO(path)


def detect(data):
    mode = data.get("detector", "hybrid")
    if mode not in ("hybrid", "yolo", "rtdetr"):
        raise ValueError("Detector inválido")
    result = rtdetr(data) if mode != "yolo" else {"texts": [], "bubbles": []}
    if mode == "rtdetr":
        return result
    page = _decode_png_base64(data["image"],"image").convert("RGB")
    prediction = segmenter().predict(source=page, imgsz=640, conf=.75, iou=.7,
                                     retina_masks=True, device="cpu", verbose=False)[0]
    masks = prediction.masks.xy if prediction.masks is not None else []
    segmented = []
    for i, box in enumerate(prediction.boxes):
        polygon = masks[i].round().astype(int).tolist() if i < len(masks) else []
        segmented.append(dict(bbox=box.xyxy[0].round().int().tolist(), classe="bubble",
                              polygon=polygon, confidence=float(box.conf.item()), source="yolo"))
    result["bubbles"] = segmented + result["bubbles"]
    return result
