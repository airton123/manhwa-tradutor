"""Gerencia um único processo Paddle por vez e libera o contexto CUDA ao encerrá-lo."""
import atexit
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
_worker = None
_fallback = None


class Worker:
    def __init__(self, device):
        self.device = device
        binary = ROOT/".venv-ocr-gpu/bin/python" if device=="gpu:0" else Path(sys.executable)
        if not binary.exists():
            raise RuntimeError("Ambiente de GPU ausente. Execute bash install.sh auto no Colab com GPU.")
        self.sock, child = socket.socketpair()
        self.sock.settimeout(1500)
        self.stream = self.sock.makefile("rb")
        env = os.environ.copy()
        if device=="gpu:0":
            env["FLAGS_allocator_strategy"]="auto_growth"
        else:
            env["CUDA_VISIBLE_DEVICES"]=""
        with child:
            self.process = subprocess.Popen(
                [str(binary),"-m","manhwa.ocr_worker",str(child.fileno()),device],
                cwd=ROOT,env=env,pass_fds=(child.fileno(),))

    def call(self, data):
        self.sock.sendall(json.dumps(data).encode()+b"\n")
        line = self.stream.readline()
        if not line:
            raise RuntimeError("Processo Paddle encerrado. Consulte .services/ocr.log")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def close(self):
        self.stream.close()
        self.sock.close()
        try:
            self.process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def release():
    global _worker,_fallback
    if _worker is not None:
        _worker.close()
    _worker = None
    _fallback = None
    return {"released":True}


atexit.register(release)


def execute(device, data):
    global _worker
    if _worker is None or _worker.device!=device:
        if _worker is not None:
            _worker.close()
            _worker=None
        _worker=Worker(device)
        _worker.info=_worker.call({"probe":True})
    if data is None:
        return dict(_worker.info)
    return dict(_worker.call(data),**_worker.info)


def run(op,data):
    global _fallback
    if op=="ocr-release":
        return release()
    mode=data.get("device","cpu")
    if mode not in ("auto","gpu","cpu"):
        raise ValueError("Selecione auto, gpu ou cpu")
    check=op=="ocr-status"
    if check:
        release()
    payload=None
    if not check:
        items=data["items"] if op=="recognize-batch" else [
            {"id":data.get("id","single"),"image":data["image"]}]
        size=int(data.get("batch_size",8))
        if not 1<=len(items)<=size<=32:
            raise ValueError("Lote de OCR inválido")
        payload={"items":items,"lang":data.get("lang","en"),"batch_size":size}
    device="cpu" if mode=="cpu" or (mode=="auto" and _fallback) else "gpu:0"
    try:
        try:
            result=execute(device,payload)
        except (OSError,ValueError,RuntimeError) as exc:
            release()
            if mode!="auto" or device=="cpu":
                raise RuntimeError(f"OCR {device}: {exc}") from exc
            _fallback=str(exc) or type(exc).__name__
            logging.warning("OCR automático mudou para CPU: %s",_fallback)
            result=execute("cpu",payload)
            result["fallback"]=_fallback
        if op=="recognize":
            result.update(result.pop("items")[0])
        return result
    finally:
        if check:
            release()
