"""Inferência PaddleOCR em um processo isolado por dispositivo (Linux/Colab)."""
import json
import socket
import sys
from functools import lru_cache


@lru_cache(maxsize=1)
def reader(lang, device, batch_size):
    from paddleocr import PaddleOCR
    return PaddleOCR(lang={"ko":"korean","ja":"japan","zh":"ch"}.get(lang,lang),
                     device=device, enable_mkldnn=False, use_doc_orientation_classify=False,
                     use_doc_unwarping=False, use_textline_orientation=False,
                     text_recognition_batch_size=batch_size)


def predict(data, device):
    import numpy as np
    from .vision import _extract_paddle_lines, _order_lines
    from .paint import _decode_png_base64
    items = data["items"]
    images = []
    for item in items:
        rgb = _decode_png_base64(item["image"],"image").convert("RGB")
        images.append(np.ascontiguousarray(np.asarray(rgb)[:,:,::-1]))
    engine = reader(data["lang"], device, data["batch_size"])
    results = list(engine.predict(images))
    if len(results) != len(items):
        raise RuntimeError("PaddleOCR retornou uma quantidade inesperada de recortes")
    rows = []
    for item,result in zip(items,results):
        lines = _order_lines(_extract_paddle_lines([result]))
        score = sum(line["score"] for line in lines)/max(1,len(lines))
        rows.append(dict(id=item["id"],text=" ".join(line["text"] for line in lines).strip(),
                         confidence=max(0., min(1.,score)), polygons=[line["poly"] for line in lines]))
    return {"items":rows}


def probe(device):
    import paddle
    if device == "gpu:0" and (not paddle.is_compiled_with_cuda() or
                               paddle.device.cuda.device_count() < 1):
        raise RuntimeError("Paddle não encontrou GPU CUDA")
    paddle.set_device(device)
    tensor = paddle.ones([1])
    if device == "gpu:0" and not tensor.place.is_gpu_place():
        raise RuntimeError("O tensor de diagnóstico não foi alocado na GPU")
    tensor.numpy()
    return {"paddle":paddle.__version__,"device":device}


def serve(fd, device):
    with socket.socket(fileno=fd) as sock, sock.makefile("rb") as stream:
        for line in stream:
            try:
                data = json.loads(line)
                result = probe(device) if data.get("probe") else predict(data,device)
                payload = json.dumps(result,allow_nan=False)
            except Exception as exc:
                payload = json.dumps({"error":f"{type(exc).__name__}: {str(exc)[:380]}"})
            sock.sendall(payload.encode()+b"\n")


if __name__=="__main__":
    serve(int(sys.argv[1]),sys.argv[2])
