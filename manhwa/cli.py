import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests
from PIL import ImageFont
from .api import PORTS
from .core import process, FONT, request

ROOT = Path(__file__).resolve().parents[1]


def health(name):
    try:
        data = requests.get(f"http://127.0.0.1:{PORTS[name]}/health", timeout=2).json()
        if data["service"] == name:
            return data["pid"]
    except (requests.RequestException, ValueError, KeyError):
        pass


def services(action):
    logs = ROOT / ".services"
    logs.mkdir(exist_ok=True)
    for name, port in PORTS.items():
        pid = health(name)
        record = logs / f"{name}.pid"
        if action == "start" and not pid:
            env = dict(os.environ, MANHWA_SERVICE=name)
            if name != "llm":
                env.pop("OPENROUTER_API_KEY", None)
            if name != "paint":
                env.pop("HF_TOKEN", None)
            binary = ROOT / f".venv-{name}/bin/python"
            with (logs / f"{name}.log").open("a") as out:
                child = subprocess.Popen([str(binary) if binary.exists() else sys.executable,
                    "-m","uvicorn","manhwa.api:app","--host","127.0.0.1","--port",str(port)],
                    env=env, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                    stdout=out, stderr=subprocess.STDOUT)
            for _ in range(60):
                if child.poll() is not None or health(name)==child.pid:
                    break
                time.sleep(.5)
            if health(name)!=child.pid:
                raise RuntimeError(f"Falha ao iniciar {name}. Veja .services/{name}.log")
            pid=child.pid
            record.write_text(str(pid))
        if action=="stop" and pid and record.exists() and record.read_text()==str(pid):
            os.kill(pid,signal.SIGTERM)
            for _ in range(60):
                if not health(name):
                    break
                time.sleep(.25)
            pid=health(name)
        print(name,port,pid or "inativo")


def doctor(path):
    checks={name:bool(health(name)) for name in PORTS}
    checks["OPENROUTER_API_KEY"]=bool(os.getenv("OPENROUTER_API_KEY"))
    checks["fonte"]=Path(FONT).is_file()
    checks["GPU NVIDIA"]=Path("/dev/nvidia0").exists()
    if path:
        checks["entrada"]=path.is_file()
    for name,ok in checks.items():
        print("OK" if ok else "FALHA",name)
    return all(checks.values())


def main():
    parser=argparse.ArgumentParser(prog="manhwa")
    sub=parser.add_subparsers(dest="cmd",required=True)
    sub.add_parser("services").add_argument("action",choices=["start","stop","status"])
    sub.add_parser("doctor").add_argument("--input",type=Path)
    sub.add_parser("update")
    sub.add_parser("warmup")
    t=sub.add_parser("translate")
    t.add_argument("input",type=Path)
    t.add_argument("--from",dest="lang",default="en")
    t.add_argument("--to",dest="target",default="pt-BR")
    t.add_argument("--width",type=int,default=1440)
    t.add_argument("--detector",choices=["hybrid","rtdetr","yolo"],default="hybrid")
    t.add_argument("--upscale",choices=["lanczos","realesrgan"],default="lanczos")
    t.add_argument("--work-dir",type=Path)
    t.add_argument("--output",type=Path)
    t.add_argument("--debug",action="store_true")
    args=parser.parse_args()
    if args.cmd=="services":
        return services(args.action)
    if args.cmd=="warmup":
        print("Carregando Ideogram 4.6 na GPU…",flush=True)
        result=request("warmup")
        print(f"Ideogram carregado em {result['ms']/1000:.1f}s")
        return 0
    if args.cmd=="update":
        if any(health(k) for k in PORTS):
            parser.error("Pare os serviços antes de atualizar.")
        if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT):
            parser.error("Existem modificações locais.")
        return subprocess.call(["git","pull","--ff-only"],cwd=ROOT)
    if not doctor(args.input):
        return 2
    if args.cmd=="doctor":
        return 0
    if not 256<=args.width<=4096:
        parser.error("Largura permitida de 256 a 4096")
    args.output=args.output or Path("output")/f"{args.input.stem}.{args.target}.cbz"
    args.work_dir=args.work_dir or Path("jobs")/str(time.time_ns())
    if args.output.exists() or args.output.with_suffix(".preview.cbz").exists() or args.work_dir.exists():
        parser.error("Use uma saída e pasta de trabalho novas.")
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.info("Trabalho %s. Imagens e textos serão enviados ao OpenRouter.",args.work_dir)
    return process(args)
