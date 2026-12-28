from __future__ import annotations

import base64
import binascii
import io
import logging
import sys
from pathlib import Path
from typing import Any

from PIL import Image

DEFAULT_WEIGHTS_REPO = "ideogram-ai/Ideogram-4.6-dev-nf4"
DEFAULT_PROMPT = (
    "Remove all text, letters, punctuation, and text outlines from the image. "
    "Reconstruct the clean background seamlessly behind the removed letters. "
    "Preserve the exact art style, colors, lighting, bubble borders, characters, "
    "composition, and framing without adding any new text or objects."
)
DEFAULT_NUM_STEPS = 12
DEFAULT_SEED = 42
MASK_THRESHOLD = 127
LAMA_METHODS = ("lama", "auto-lama")
METHODS = ("ideogram", "auto", "opencv", *LAMA_METHODS)

_PIPELINE: Any = None
_LOADED_REPO: str | None = None
log = logging.getLogger("manhwa.api")


def _log_memory(torch, stage):
    free, total = torch.cuda.mem_get_info()
    try:
        group = Path("/sys/fs/cgroup")
        current = int((group / "memory.current").read_text())
        limit = int((group / "memory.max").read_text())
        ram = f"{current / 2**30:.1f}/{limit / 2**30:.1f} GiB usados"
    except (OSError, ValueError):
        ram = "limite indisponível"
    log.info("Ideogram · %s · %s · VRAM livre %.1f/%.1f GiB · RAM do ambiente %s",
             stage, torch.cuda.get_device_name(), free / 2**30, total / 2**30, ram)


def _decode_png_base64(value: Any, field_name: str) -> Image.Image:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Campo '{field_name}' deve ser uma string base64 PNG nao vazia.")
    raw = value.strip()
    if raw.startswith("data:"):
        raise ValueError(f"Campo '{field_name}' deve conter apenas base64 puro, sem prefixo data URI.")
    try:
        payload = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Campo '{field_name}' contem base64 invalido.") from exc

    try:
        img = Image.open(io.BytesIO(payload))
        if img.format != "PNG":
            raise ValueError(f"Campo '{field_name}' deve ser uma imagem PNG.")
        img.load()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Campo '{field_name}' nao pode ser decodificado como PNG.") from exc

    return img


def _encode_png_base64(img: Image.Image) -> str:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _load_pipeline(weights_repo: str = DEFAULT_WEIGHTS_REPO) -> Any:
    global _PIPELINE, _LOADED_REPO

    if _PIPELINE is not None and _LOADED_REPO == weights_repo:
        return _PIPELINE

    lama = sys.modules.get(f"{__package__}.lama")
    if lama is not None:
        lama.load.cache_clear()
    log.info("Ideogram · importando PyTorch e ideogram4")
    import torch
    from ideogram4 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel: Ideogram 4.6 NF4 requer GPU CUDA.")

    config = Ideogram4_6PipelineConfig()
    config.weights_repo = weights_repo

    _log_memory(torch, "iniciando from_pretrained")
    _PIPELINE = Ideogram4_6Pipeline.from_pretrained(
        config=config,
        device="cuda",
        dtype=torch.bfloat16,
    )
    _LOADED_REPO = weights_repo
    _log_memory(torch, "pesos carregados")
    return _PIPELINE


def prepare_reference(image):
    """Amplia recortes pequenos e completa a borda sem distorcer a arte."""
    from math import ceil
    import numpy as np
    w, h = image.size
    scale = min(2048 / max(w,h), max(1, 256 / min(w,h)))
    w,h = (max(1,round(n*scale)) for n in image.size)
    resized = image.resize((w,h), Image.Resampling.LANCZOS)
    minimum = max(256, ceil(max(w,h)/5))
    W,H = (64 * ceil(max(n,minimum)/64) for n in (w,h))
    x,y = (W-w)//2,(H-h)//2
    padded = np.pad(np.asarray(resized), ((y,H-h-y),(x,W-w-x),(0,0)),mode="edge")
    return Image.fromarray(padded), (x,y,x+w,y+h)


def release():
    global _PIPELINE, _LOADED_REPO
    if _PIPELINE is not None:
        import gc
        import torch
        _PIPELINE = _LOADED_REPO = None
        gc.collect()
        torch.cuda.empty_cache()
    return {"released":True}


def warmup(method):
    if method not in METHODS:
        raise ValueError("Método de inpaint desconhecido")
    if method in LAMA_METHODS:
        release()
        from . import lama
        lama.load()
        return {"loaded": True, "method": method, **lama.INFO}
    if method in ("auto", "opencv"):
        import cv2
    if method in ("ideogram", "auto"):
        _load_pipeline()
    return {"loaded": True, "method": method}


def looks_like_plain_text(pixels, flags, color):
    """Só aceita tinta contrastante em fundo claro ou escuro, sem detalhes coloridos."""
    import cv2
    import numpy as np
    inside = flags > 0
    values = pixels[inside].astype(np.int16)
    variation = np.abs(values - color).max(axis=1)
    if (variation <= 12).mean() < .40:
        return False
    # Estima a tinta a partir do extremo mais distante do fundo. A suavização
    # das letras deve produzir cores no segmento entre essa tinta e o fundo.
    ink = np.median(values[variation >= np.percentile(variation,98)],axis=0)
    direction = ink-color
    if np.linalg.norm(direction) < 100:
        return False
    alpha = np.clip(((values-color) @ direction) / (direction @ direction),0,1)
    residual = np.abs(values-(color+alpha[:,None]*direction)).max(axis=1)
    if np.count_nonzero(residual > 18) > max(3,len(values)*.001):
        return False
    # Sombras e gradientes largos são diferentes das bordas finas das letras.
    mid = np.zeros_like(flags)
    mid[inside] = ((alpha > .08) & (alpha < .92)).astype(np.uint8)
    if cv2.erode(mid,np.ones((5,5),np.uint8)).any():
        return False
    # Linhas atravessando o limite da máscara podem ser parte da ilustração.
    edge = inside & (cv2.erode(flags,np.ones((5,5),np.uint8)) == 0)
    if np.count_nonzero(edge[inside] & (variation > 35)) > 4:
        return False
    return True


def fast_cleanup(original, mask, method):
    """Examina uma faixa externa à máscara. Só preenche cores quase constantes."""
    import cv2
    import numpy as np
    pixels = np.asarray(original)
    flags = np.asarray(mask)
    rim = (cv2.dilate(flags, np.ones((13,13),np.uint8)) > 0) & (flags == 0)
    samples = pixels[rim]
    if len(samples) >= 64:
        color = np.median(samples,axis=0)
        differences = np.abs(samples-color).max(axis=1)
        if ((differences <= 8).mean() >= .99 and differences.max() <= 40
                and looks_like_plain_text(pixels,flags,color)):
            filled = pixels.copy()
            filled[flags > 0] = color.round().astype(np.uint8)
            return Image.fromarray(filled), "solid"
    if method == "auto":
        return None, "ideogram"
    if method == "auto-lama":
        return None, "lama"
    if not rim.any():
        raise ValueError("Máscara sem contexto para o OpenCV")
    restored = cv2.inpaint(pixels,flags,3,cv2.INPAINT_TELEA)
    return Image.fromarray(restored), "opencv"


def inpaint(data: dict[str, Any]) -> dict[str, Any]:
    """Remove texto nas regioes brancas da mascara usando o metodo escolhido.

    Entrada:
        data: dict com chaves obrigatorias:
            - "image": PNG em base64 puro (recorte com contexto)
            - "mask": PNG em base64 puro (mascara branca sobre as letras)
          Chaves opcionais:
            - "prompt": instrucao de remocao de texto
            - "num_steps": numero de passos de inferencia (padrao: 12)
            - "seed": semente (padrao: 42)
            - "snapback": bool (padrao: True)
            - "weights_repo": repositorio Hugging Face (padrao: ideogram-ai/Ideogram-4.6-dev-nf4)

    Retorno:
        {"image": "<PNG limpo em base64 puro>"} com mesmo tamanho do recorte
        e alteracoes restritas estritamente aos pixels brancos da mascara.
    """
    if not isinstance(data, dict):
        raise ValueError("Entrada deve ser um dict.")

    method = data.get("method","ideogram")
    if method not in METHODS:
        raise ValueError("Método de inpaint desconhecido")
    original = _decode_png_base64(data.get("image"), "image")
    mask_img = _decode_png_base64(data.get("mask"), "mask")

    if original.size != mask_img.size:
        raise ValueError(
            f"Dimensoes incompativeis entre 'image' {original.size} e 'mask' {mask_img.size}."
        )

    binary_mask = mask_img.convert("L").point(
        lambda p: 255 if p > MASK_THRESHOLD else 0,
        mode="L",
    )

    if binary_mask.getbbox() is None:
        return {"image": _encode_png_base64(original), "method": "empty"}

    prompt = data.get("prompt") or DEFAULT_PROMPT
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Campo 'prompt' deve ser uma string nao vazia.")

    num_steps = int(data.get("num_steps", DEFAULT_NUM_STEPS))
    seed = data.get("seed", DEFAULT_SEED)
    if seed is not None:
        seed = int(seed)
    snapback = bool(data.get("snapback", True))
    weights_repo = data.get("weights_repo") or DEFAULT_WEIGHTS_REPO

    has_alpha = original.mode in ("RGBA", "LA")
    alpha_channel = original.convert("RGBA").getchannel("A") if has_alpha else None
    original_rgb = original.convert("RGB")
    if method not in ("ideogram", "lama"):
        fast,used = fast_cleanup(original_rgb,binary_mask,method)
        if fast is not None:
            output = Image.composite(fast, original_rgb, binary_mask)
            if alpha_channel is not None:
                output.putalpha(alpha_channel)
            return {"image": _encode_png_base64(output), "method": used}
    if method in LAMA_METHODS:
        release()
        from . import lama
        restored = lama.restore(original_rgb, binary_mask)
        output = Image.composite(restored, original_rgb, binary_mask)
        if alpha_channel is not None:
            output.putalpha(alpha_channel)
        return {"image": _encode_png_base64(output), "method": "lama", **lama.INFO}
    reference, inner = prepare_reference(original_rgb)

    import torch

    pipeline = _load_pipeline(weights_repo)
    with torch.inference_mode():
        results = pipeline(
            prompts=prompt,
            reference_images=[[reference]],
            num_steps=num_steps,
            seed=seed,
            snapback=snapback,
        )

    if not results:
        raise RuntimeError("Ideogram 4.6 nao retornou nenhuma imagem.")

    edited_rgb = results[0].convert("RGB").resize(reference.size, Image.Resampling.LANCZOS).crop(inner)
    if edited_rgb.size != original_rgb.size:
        edited_rgb = edited_rgb.resize(original_rgb.size, Image.Resampling.LANCZOS)

    composited_rgb = Image.composite(edited_rgb, original_rgb, binary_mask)

    if alpha_channel is not None:
        output_img = composited_rgb.convert("RGBA")
        output_img.putalpha(alpha_channel)
    else:
        output_img = composited_rgb

    return {"image": _encode_png_base64(output_img), "model_size": reference.size, "method":"ideogram"}
