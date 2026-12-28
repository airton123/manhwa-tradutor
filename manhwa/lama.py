"""LaMa da OpenCV. Uma sessão CUDA por processo da API de inpaint."""
import hashlib
import json
import logging
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODEL = "opencv/inpainting_lama"
FILE = "inpainting_lama_2025jan.onnx"
SHA256 = "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2"
SIZE = (512, 512)
CUDA = "CUDAExecutionProvider"
INFO = dict(model=MODEL, model_size=SIZE, device="cuda:0", provider=CUDA)


def _prepare_weights(path, folder):
    """Resolve pesos constantes antes de entregar o grafo ao provedor CUDA."""
    import onnx
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    model = onnx.load(path)
    graph = model.graph
    constants = {t.name: t for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = attr.t

    keep = []
    consumed = set()
    count = 0
    for node in graph.node:
        if node.op_type != "DequantizeLinear" or not all(k in constants for k in node.input if k):
            keep.append(node)
            continue
        feeds = {k: numpy_helper.to_array(constants[k]) for k in node.input if k}
        # A referência ONNX aplica escala, ponto zero e eixo por canal do arquivo.
        weight, = ReferenceEvaluator(node).run(None, feeds)
        graph.initializer.append(numpy_helper.from_array(weight, name=node.output[0]))
        consumed.update(feeds)
        count += 1

    if not count:
        return path
    # Preserve escalas e pesos compartilhados por operações que continuam no grafo.
    used = {k for node in keep for k in node.input}
    used.update(v.name for v in (*graph.input, *graph.output))
    unused = consumed - used
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in unused:
            del graph.initializer[i]
    del graph.node[:]
    graph.node.extend(keep)
    prepared = Path(folder) / "lama.onnx"
    onnx.save(model, str(prepared))
    logging.getLogger("manhwa.api").info("LaMa · %d operações DequantizeLinear pré-calculadas", count)
    return str(prepared)


def _infer(session, image, mask):
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    blob = cv2.dnn.blobFromImage(bgr, 0.00392, SIZE)
    flags = cv2.dnn.blobFromImage(np.asarray(mask), 1.0, SIZE)
    if not flags.any():
        raise ValueError("Máscara vazia após redimensionamento para LaMa")
    result = session.run(None, {"image": blob, "mask": (flags > 0).astype(np.float32)})[0]
    if result.shape != (1, 3, *SIZE) or not np.isfinite(result).all():
        raise RuntimeError("Saída inválida do LaMa")
    pixels = result[0].transpose(1, 2, 0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(cv2.resize(pixels, image.size), cv2.COLOR_BGR2RGB))


@lru_cache(maxsize=1)
def load():
    # O PyTorch carrega as bibliotecas CUDA e cuDNN antes do ONNX Runtime.
    import torch
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    if not torch.cuda.is_available() or CUDA not in ort.get_available_providers():
        raise RuntimeError("LaMa requer GPU NVIDIA e onnxruntime-gpu. Confira o runtime e repita a instalação.")
    path = hf_hub_download(repo_id=MODEL, filename=FILE, token=False)
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise RuntimeError("O SHA-256 do modelo LaMa difere da versão esperada.")

    with tempfile.TemporaryDirectory() as folder:
        path = _prepare_weights(path, folder)
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(folder) / "lama")
        providers = [(CUDA, {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"})]
        session = ort.InferenceSession(path, sess_options=options, providers=providers)
        session.disable_fallback()
        if session.get_providers()[0] != CUDA:
            raise RuntimeError("LaMa não iniciou em CUDA. Confira CUDA e cuDNN em logs/inpaint.txt.")
        mask = Image.new("L", SIZE)
        mask.paste(255, (200, 200, 312, 312))
        _infer(session, Image.new("RGB", SIZE, "white"), mask)
        events = json.loads(Path(session.end_profiling()).read_text(encoding="utf8"))
    nodes = [e["args"] for e in events if e.get("args", {}).get("provider")]
    if not any(n["provider"] == CUDA and "Conv" in n.get("op_name", "") for n in nodes):
        raise RuntimeError("O aquecimento do LaMa não confirmou convoluções na GPU.")
    cpu = sorted({n.get("op_name", "?") for n in nodes if n["provider"] == "CPUExecutionProvider"})
    logging.getLogger("manhwa.api").info("LaMa CUDA · %s · operações na CPU %s",
                                         torch.cuda.get_device_name(0), cpu)
    return session


def restore(image, mask):
    return _infer(load(), image, mask)
