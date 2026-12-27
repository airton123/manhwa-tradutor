"""YOLO e RT-DETR no dispositivo selecionado, em processo isolado por capítulo."""
import atexit
from functools import lru_cache
import multiprocessing
from .paint import _decode_png_base64


@lru_cache(maxsize=1)
def segmenter():
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    path = hf_hub_download("midgramr/speech-bubble-seg-manhwa-v2",
                           "speech-bubble-seg-manhwa-v2.pt")
    return YOLO(path)


@lru_cache(maxsize=1)
def transformer(device):
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection
    repo = "ogkalu/comic-text-and-bubble-detector"
    processor = RTDetrImageProcessor.from_pretrained(repo)
    model = RTDetrV2ForObjectDetection.from_pretrained(repo).eval().to(device)
    return processor,model


def infer(data,device):
    import torch
    mode = data.get("detector","hybrid")
    if mode not in ("hybrid","yolo","rtdetr"):
        raise ValueError("Detector inválido")
    page = _decode_png_base64(data["image"],"image").convert("RGB")
    result = {"texts":[],"bubbles":[],"devices":{}}
    if mode != "yolo":
        processor,model = transformer(device)
        with torch.inference_mode():
            inputs = processor(images=page,return_tensors="pt").to(device)
            output = model(**inputs)
            boxes = processor.post_process_object_detection(
                output,threshold=.35,target_sizes=[(page.height,page.width)])[0]
        result["devices"]["rtdetr"] = str(next(model.parameters()).device)
        for label,box,score in zip(boxes["labels"].tolist(),boxes["boxes"].round().int().tolist(),
                                   boxes["scores"].tolist()):
            cls = model.config.id2label[label]
            key = "bubbles" if cls=="bubble" else "texts"
            result[key].append(dict(bbox=box,classe=cls,confidence=score,source="rtdetr"))
    if mode != "rtdetr":
        model = segmenter()
        prediction = model.predict(source=page,imgsz=640,conf=.75,iou=.7,
                                   retina_masks=True,device=0 if device=="cuda:0" else "cpu",
                                   verbose=False)[0]
        result["devices"]["yolo"] = str(model.predictor.device)
        masks = prediction.masks.xy if prediction.masks is not None else []
        segmented = []
        for i,box in enumerate(prediction.boxes):
            polygon = masks[i].round().astype(int).tolist() if i<len(masks) else []
            segmented.append(dict(bbox=box.xyxy[0].round().int().tolist(),classe="bubble",
                                  polygon=polygon,confidence=float(box.conf.item()),source="yolo"))
        result["bubbles"] = segmented + result["bubbles"]
    if any(actual!=device for actual in result["devices"].values()):
        raise RuntimeError(f"Dispositivo divergente: {result['devices']}, esperado {device}")
    return result


def worker(pipe,device):
    with pipe:
        try:
            import torch
            if device=="cuda:0":
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA indisponível no PyTorch dos detectores")
                torch.ones(1,device=device).cpu()
            pipe.send({"device":device,"torch":str(torch.__version__)})
            while True:
                data=pipe.recv()
                if data is None:
                    return
                pipe.send(infer(data,device))
        except (EOFError,BrokenPipeError):
            return
        except Exception as exc:
            pipe.send({"error":f"{type(exc).__name__}: {str(exc)[:400]}"})


class DetectorProcess:
    def __init__(self,device):
        ctx=multiprocessing.get_context("spawn")
        self.pipe,child=ctx.Pipe()
        self.device=device
        self.process=ctx.Process(target=worker,args=(child,device),daemon=True)
        with child:
            self.process.start()
        try:
            self.info=self.receive()
        except Exception:
            self.close()
            raise

    def receive(self):
        if not self.pipe.poll(900):
            raise TimeoutError("Tempo excedido no detector")
        response=self.pipe.recv()
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def close(self):
        try:
            self.pipe.send(None)
        except OSError:
            pass
        self.pipe.close()
        self.process.join(5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.process.close()


_active=None
_fallback=None


def release():
    global _active,_fallback
    if _active is not None:
        _active.close()
        _active=None
    _fallback=None
    return {"released":True}


atexit.register(release)


def execute(device,data):
    global _active
    if _active is None or _active.device!=device:
        if _active is not None:
            _active.close()
            _active=None
        _active=DetectorProcess(device)
    if data is None:
        return dict(_active.info)
    _active.pipe.send(data)
    return dict(_active.receive(),**_active.info)


def run(operation,data):
    global _fallback
    if operation=="detector-release":
        return release()
    choice=data.get("device","auto")
    if choice not in ("auto","cpu","gpu"):
        raise ValueError("Selecione auto, gpu ou cpu")
    probe=operation=="detector-status"
    if probe:
        release()
    device="cpu" if choice=="cpu" or (choice=="auto" and _fallback) else "cuda:0"
    payload=None if probe else data
    try:
        try:
            result=execute(device,payload)
        except (RuntimeError,OSError,EOFError) as exc:
            release()
            reason=str(exc) or "Processo do detector encerrado"
            if choice!="auto" or device=="cpu":
                raise RuntimeError(f"Detector {device}: {reason}") from exc
            _fallback=reason
            result=execute("cpu",payload)
            result["fallback"]=reason
        return result
    finally:
        if probe:
            release()
