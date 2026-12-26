"""Detecção RT-DETR-v2 e reconhecimento com PaddleOCR."""
from __future__ import annotations
import numpy as np
import threading
import logging
from typing import Any
log = logging.getLogger(__name__)
_ocr_infer_lock = threading.Lock()
import base64
import io
from functools import lru_cache
from PIL import Image


def decode(data):
    return Image.open(io.BytesIO(base64.b64decode(data["image"]))).convert("RGB")


@lru_cache(maxsize=1)
def detector():
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection
    repo = "ogkalu/comic-text-and-bubble-detector"
    return RTDetrImageProcessor.from_pretrained(repo), RTDetrV2ForObjectDetection.from_pretrained(repo).eval()


def detect(data):
    import torch
    im = decode(data)
    processor, model = detector()
    with torch.inference_mode():
        output = model(**processor(images=im, return_tensors="pt"))
        result = processor.post_process_object_detection(
            output, threshold=.35, target_sizes=[(im.height,im.width)])[0]
    groups = {"bubbles":[], "texts":[]}
    for label,box,score in zip(result["labels"],result["boxes"],result["scores"]):
        cls = model.config.id2label[int(label)]
        group = "bubbles" if cls=="bubble" else "texts"
        groups[group].append(dict(bbox=box.round().int().tolist(),classe=cls,confidence=float(score)))
    return groups


@lru_cache(maxsize=1)
def reader(lang):
    from paddleocr import PaddleOCR
    return PaddleOCR(lang={"ko":"korean","ja":"japan","zh":"ch"}.get(lang,lang),device="cpu",
                     enable_mkldnn=False, use_doc_orientation_classify=False,
                     use_doc_unwarping=False,use_textline_orientation=False)


def _run_paddle(reader: Any, image_array: np.ndarray):
    # PaddleOCR 3.x recomenda predict(); ocr() fica como compatibilidade.
    predict = getattr(reader, "predict", None)
    if callable(predict):
        return predict(image_array)
    return reader.ocr(image_array)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _coord(value: Any) -> int | float:
    number = float(value)
    rounded = int(round(number))
    if abs(number - rounded) < 1e-6:
        return rounded
    return round(number, 2)


def _as_list(value: Any) -> Any:
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            return value
    return value


def _is_number_pair(value: Any) -> bool:
    value = _as_list(value)
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and _is_number(value[0])
        and _is_number(value[1])
    )


def _to_polygon(value: Any) -> list[list[int | float]] | None:
    """Converte rec_polys/rec_boxes em lista de pontos [[x, y], ...]."""
    value = _as_list(value)
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        return None

    points: list[tuple[Any, Any]] = []
    if all(_is_number(v) for v in value):
        if len(value) == 4:
            # rec_boxes: [x1, y1, x2, y2] -> quatro cantos.
            x1, y1, x2, y2 = value
            points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        elif len(value) == 8:
            points = [
                (value[0], value[1]),
                (value[2], value[3]),
                (value[4], value[5]),
                (value[6], value[7]),
            ]
        else:
            return None
    else:
        for point in value:
            point = _as_list(point)
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                return None
            if not (_is_number(point[0]) and _is_number(point[1])):
                return None
            points.append((point[0], point[1]))

    if len(points) < 3:
        return None
    try:
        return [[_coord(x), _coord(y)] for x, y in points]
    except (TypeError, ValueError, OverflowError):
        return None


def _looks_like_single_polygon(value: Any) -> bool:
    value = _as_list(value)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        return False
    if all(_is_number(v) for v in value):
        return len(value) in (4, 8)
    return all(_is_number_pair(p) for p in value)


def _normalize_polygon_sequence(polys: Any, expected_count: int) -> list[Any]:
    polys = _as_list(polys)
    if polys is None:
        return []
    if isinstance(polys, np.ndarray):
        polys = polys.tolist()
    if not isinstance(polys, (list, tuple)):
        return []
    if expected_count == 1:
        if _looks_like_single_polygon(polys):
            return [polys]
        if len(polys) == 1:
            return [polys[0]]
    return list(polys)


def _mapping_get(mapping: Any, *keys: str) -> Any:
    for key in keys:
        try:
            if key in mapping:
                value = mapping[key]
                if value is not None:
                    return value
        except Exception:
            pass
        value = getattr(mapping, key, None)
        if value is not None:
            return value
    return None


def _as_result_mapping(item: Any) -> Any | None:
    """Obtém um mapping com rec_texts a partir de OCRResult/dict/wrappers."""
    if item is None:
        return None

    if isinstance(item, dict) or hasattr(item, "keys"):
        try:
            keys = set(item.keys())
        except Exception:
            keys = set()
        if keys & {"rec_texts", "texts"}:
            return item

    for attr in ("json", "res"):
        value = getattr(item, attr, None)
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None
        if isinstance(value, dict):
            if "res" in value and isinstance(value["res"], dict) and not (
                {"rec_texts", "texts"} & set(value.keys())
            ):
                value = value["res"]
            if {"rec_texts", "texts"} & set(value.keys()):
                return value

    if hasattr(item, "rec_texts") or hasattr(item, "texts"):
        return item
    return None


def _parse_result_mapping(mapping: Any) -> list[dict]:
    texts = _mapping_get(mapping, "rec_texts", "texts")
    if texts is None:
        return []
    texts = _as_list(texts)
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, (list, tuple)):
        return []

    scores = _as_list(_mapping_get(mapping, "rec_scores", "scores"))
    if not isinstance(scores, (list, tuple)):
        scores = []

    polys_raw = _mapping_get(mapping, "rec_polys", "dt_polys")
    if polys_raw is None:
        polys_raw = _mapping_get(mapping, "rec_boxes", "boxes")
    polys = _normalize_polygon_sequence(polys_raw, len(texts))

    lines: list[dict] = []
    for index, text in enumerate(texts):
        if text is None:
            continue
        line_text = str(text).strip()
        if not line_text:
            continue
        if index >= len(polys):
            continue
        polygon = _to_polygon(polys[index])
        if polygon is None:
            continue
        score = _to_float(scores[index], 0.0) if index < len(scores) else 0.0
        lines.append({"text": line_text, "score": score, "poly": polygon})
    return lines


def _is_legacy_line(item: Any) -> bool:
    if not isinstance(item, (list, tuple)) or len(item) < 2:
        return False
    second = item[1]
    if isinstance(second, (list, tuple)) and len(second) >= 2:
        return isinstance(second[0], str) and _is_number(second[1])
    return (
        len(item) >= 3
        and isinstance(second, str)
        and _is_number(item[2])
        and _looks_like_single_polygon(item[0])
    )


def _parse_legacy_line(item: Any) -> dict | None:
    polygon = _to_polygon(item[0])
    if polygon is None:
        return None
    second = item[1]
    if isinstance(second, (list, tuple)) and len(second) >= 2:
        text = str(second[0]).strip()
        score = _to_float(second[1], 0.0)
    else:
        text = str(second).strip()
        score = _to_float(item[2], 0.0) if len(item) >= 3 else 0.0
    if not text:
        return None
    return {"text": text, "score": score, "poly": polygon}


def _extract_paddle_lines(results: Any) -> list[dict]:
    """Extrai linhas de resultados PaddleOCR 2.x/3.x sem depender do formato exato."""
    lines: list[dict] = []
    visited: set[int] = set()

    def visit(item: Any, depth: int = 0) -> None:
        if item is None or depth > 8:
            return
        if isinstance(item, (dict, list, tuple, str, bytes, int, float, np.number)):
            pass
        else:
            obj_id = id(item)
            if obj_id in visited:
                return
            visited.add(obj_id)

        mapping = _as_result_mapping(item)
        if mapping is not None:
            lines.extend(_parse_result_mapping(mapping))
            return

        if _is_legacy_line(item):
            line = _parse_legacy_line(item)
            if line is not None:
                lines.append(line)
            return

        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child, depth + 1)

    visit(results)
    return lines


def _order_lines(lines: list[dict]) -> list[dict]:
    """Ordena linhas em inglês: topo->base e esquerda->direita na mesma faixa."""
    if len(lines) <= 1:
        return list(lines)

    items: list[dict] = []
    for line in lines:
        xs = [float(p[0]) for p in line["poly"]]
        ys = [float(p[1]) for p in line["poly"]]
        y1, y2 = min(ys), max(ys)
        items.append(
            {
                "line": line,
                "x1": min(xs),
                "cy": (y1 + y2) / 2.0,
                "h": max(1.0, y2 - y1),
            }
        )

    items.sort(key=lambda it: (it["cy"], it["x1"]))
    rows: list[dict] = []
    for item in items:
        best_row = None
        best_delta = None
        for row in rows:
            tolerance = 0.5 * min(item["h"], row["h"])
            delta = abs(item["cy"] - row["cy"])
            if delta <= tolerance and (best_delta is None or delta < best_delta):
                best_row = row
                best_delta = delta
        if best_row is None:
            rows.append({"items": [item], "cy": item["cy"], "h": item["h"]})
        else:
            best_row["items"].append(item)
            count = len(best_row["items"])
            best_row["cy"] = sum(i["cy"] for i in best_row["items"]) / count
            best_row["h"] = sum(i["h"] for i in best_row["items"]) / count

    rows.sort(key=lambda row: row["cy"])
    ordered: list[dict] = []
    for row in rows:
        row["items"].sort(key=lambda it: (it["x1"], it["cy"]))
        ordered.extend(it["line"] for it in row["items"])
    return ordered


def recognize(data: dict) -> dict:
    """Reconhece texto em um recorte PNG (base64) com PaddleOCR 3.x em CPU.

    Retorno::

        {
            "text": "linha 1 linha 2",
            "confidence": 0.93,
            "polygons": [[[x1, y1], [x2, y2], [x3, y3], [x4, y4]], ...],
        }

    Os polígonos estão em pixels locais do recorte, um por linha reconhecida,
    na ordem de leitura.
    """
    image = decode(data)
    lang = data.get("lang","en")
    engine = reader(lang)

    image_array = np.ascontiguousarray(np.asarray(image, dtype=np.uint8)[:, :, ::-1])
    with _ocr_infer_lock:
        results = _run_paddle(engine, image_array)

    lines = _order_lines(_extract_paddle_lines(results))
    if not lines:
        return {"text": "", "confidence": 0.0, "polygons": []}

    text = " ".join(line["text"] for line in lines).strip()
    confidence = sum(line["score"] for line in lines) / len(lines)
    confidence = max(0.0, min(1.0, float(confidence)))
    polygons = [line["poly"] for line in lines]
    return {"text": text, "confidence": confidence, "polygons": polygons}

