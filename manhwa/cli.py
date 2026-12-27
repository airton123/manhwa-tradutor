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
from .core import process, FONT, request, preload_translator
from .paint import METHODS
from .hymt import TRANSLATORS

ROOT = Path(__file__).resolve().parents[1]


def health(name):
    try:
        data = requests.get(f"http://127.0.0.1:{PORTS[name]}/health", timeout=2).json()
        if data["service"] == name:
            return data["pid"]
    except (requests.RequestException, ValueError, KeyError):
        pass


def services(action):
    state = ROOT / ".services"
    state.mkdir(exist_ok=True)
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    if action=="start":
        print("Logs das APIs:",logs)
    for name, port in PORTS.items():
        pid = health(name)
        record = state / f"{name}.pid"
        logfile = logs / ("inpaint.txt" if name=="paint" else f"{name}.txt")
        if action == "start" and not pid:
            env = dict(os.environ, MANHWA_SERVICE=name, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            if name != "llm":
                env.pop("OPENROUTER_API_KEY", None)
            if name not in ("paint","llm"):
                env.pop("HF_TOKEN", None)
            binary = ROOT / f".venv-{name}/bin/python"
            with logfile.open("a", encoding="utf-8") as out:
                print(time.strftime("%Y-%m-%d %H:%M:%S"),"· Iniciando",name,"na porta",port,file=out,flush=True)
                child = subprocess.Popen([str(binary) if binary.exists() else sys.executable,
                    "-m","uvicorn","manhwa.api:app","--host","127.0.0.1","--port",str(port)],
                    env=env, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                    stdout=out, stderr=subprocess.STDOUT)
            for _ in range(60):
                if child.poll() is not None or health(name)==child.pid:
                    break
                time.sleep(.5)
            if health(name)!=child.pid:
                raise RuntimeError(f"Falha ao iniciar {name}. Veja {logfile}")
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


def doctor(path, inpaint="ideogram", ocr_device="auto", detector_device="auto",translator="openrouter"):
    checks={name:bool(health(name)) for name in PORTS}
    if translator!="openrouter" and checks["llm"]:
        try:
            info=request("translator-status",translator=translator)
            state="carregado" if info.get("loaded") else "sob demanda"
            print(f"Tradução · {translator} · {info['device']} · {state} · revisão OCR via OpenRouter")
        except (requests.RequestException,RuntimeError) as exc:
            print("Falha no diagnóstico do HY-MT3:",exc)
            checks["llm"]=False
    if checks["detector"]:
        try:
            result=request("detector-status",device=detector_device)
            print(f"Detector · solicitado {detector_device} · disponível {result['device']} · PyTorch {result['torch']}",flush=True)
            if result.get("fallback"):
                print("AVISO · detector em CPU:",result["fallback"])
        except (requests.RequestException,RuntimeError) as exc:
            print("Falha no diagnóstico do detector:",exc)
            checks["detector"]=False
    if checks["ocr"]:
        try:
            result=request("ocr-status",device=ocr_device)
            print(f"OCR · solicitado {ocr_device} · disponível {result['device']} · Paddle {result['paddle']}",flush=True)
            if result.get("fallback"):
                print("AVISO · GPU indisponível:",result["fallback"])
        except (requests.RequestException,RuntimeError) as exc:
            print("Falha no diagnóstico do PaddleOCR:",exc)
            checks["ocr"]=False
    checks["OPENROUTER_API_KEY"]=bool(os.getenv("OPENROUTER_API_KEY"))
    checks["fonte"]=Path(FONT).is_file()
    if inpaint != "opencv":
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
    check=sub.add_parser("doctor")
    check.add_argument("--input",type=Path)
    check.add_argument("--translator",choices=TRANSLATORS,default="openrouter")
    check.add_argument("--inpaint",choices=METHODS,default="ideogram")
    check.add_argument("--ocr-device",choices=["auto","cpu","gpu"],default="auto")
    check.add_argument("--detector-device",choices=["auto","cpu","gpu"],default="auto")
    sub.add_parser("update")
    warmup=sub.add_parser("warmup").add_mutually_exclusive_group()
    warmup.add_argument("--inpaint",choices=METHODS,default="ideogram")
    warmup.add_argument("--translator",choices=TRANSLATORS)
    listing=sub.add_parser("jobs")
    listing.add_argument("path",type=Path,nargs="?",default=Path("jobs"))
    listing.add_argument("--page",type=int)
    for action in ("resume","retry","render"):
        command = sub.add_parser(action)
        command.add_argument("job",type=Path,help="Pasta que contém capitulo.json")
        command.add_argument("--output",type=Path)
        command.add_argument("--debug",action="store_true")
        command.add_argument("--inpaint",choices=METHODS)
        if action!="render":
            command.add_argument("--translator",choices=TRANSLATORS)
            command.add_argument("--translation-batch-size",type=int,choices=range(1,101),metavar="1..100")
        command.set_defaults(page=None, region=None, input=None, text=None, translations=None,
                             from_stage={"resume":"auto","retry":"translate","render":"render"}[action])
        if action=="resume":
            command.add_argument("--detector-device",choices=["auto","cpu","gpu"])
            command.add_argument("--ocr-device",choices=["auto","cpu","gpu"])
            command.add_argument("--ocr-batch-size",type=int,choices=range(1,33),metavar="1..32")
            command.add_argument("--input",type=Path,help="ZIP ou imagem original movida")
            command.add_argument("--from-stage",choices=["auto","translate","render"],default="auto")
        else:
            scope=command.add_mutually_exclusive_group(required=action=="retry")
            scope.add_argument("--page",type=int,help="Número da página, a partir de 1")
            scope.add_argument("--region",help="ID da fala, por exemplo p0015-t3")
            if action=="retry":
                command.add_argument("--text",help="Tradução manual para --region")
            else:
                command.add_argument("--translations",type=Path,help="JSON com ID e tradução")
    t=sub.add_parser("translate")
    t.add_argument("input",type=Path)
    t.add_argument("--from",dest="lang",default="en")
    t.add_argument("--to",dest="target",default="pt-BR")
    t.add_argument("--translator",choices=TRANSLATORS,default="openrouter")
    t.add_argument("--preload-translator",action="store_true")
    t.add_argument("--translation-batch-size",type=int,choices=range(1,101),metavar="1..100",default=20)
    t.add_argument("--width",type=int,default=1440)
    t.add_argument("--detector",choices=["hybrid","rtdetr","yolo"],default="hybrid")
    t.add_argument("--detector-device",choices=["auto","cpu","gpu"],default="auto")
    t.add_argument("--upscale",choices=["lanczos","realesrgan"],default="lanczos")
    t.add_argument("--inpaint",choices=METHODS,default="ideogram")
    t.add_argument("--ocr-device",choices=["auto","cpu","gpu"],default="auto")
    t.add_argument("--ocr-batch-size",type=int,choices=range(1,33),metavar="1..32",default=8)
    t.add_argument("--work-dir",type=Path)
    t.add_argument("--output",type=Path)
    t.add_argument("--debug",action="store_true")
    args=parser.parse_args()
    if args.cmd=="jobs":
        from .jobs import list_jobs
        try:
            return list_jobs(args.path,args.page)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
    if args.cmd in ("resume","retry","render"):
        from .jobs import recover
        logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s")
        try:
            return recover(args)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    if args.cmd=="services":
        return services(args.action)
    if args.cmd=="warmup":
        if args.translator:
            try:
                preload_translator(args.translator)
            except (requests.RequestException,RuntimeError) as exc:
                parser.error(str(exc))
            return 0
        print(f"Preparando inpaint · {args.inpaint}",flush=True)
        result=request("warmup",method=args.inpaint)
        if result.get("method","ideogram") != args.inpaint:
            parser.error("Reinicie as APIs para ativar o novo método.")
        print(f"{args.inpaint} pronto em {result['ms']/1000:.1f}s")
        return 0
    if args.cmd=="update":
        if any(health(k) for k in PORTS):
            parser.error("Pare os serviços antes de atualizar.")
        if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT):
            parser.error("Existem modificações locais.")
        return subprocess.call(["git","pull","--ff-only"],cwd=ROOT)
    if not doctor(args.input,args.inpaint,args.ocr_device,args.detector_device,args.translator):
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
    logging.info("Trabalho %s · revisão OCR via OpenRouter · tradução %s",args.work_dir,args.translator)
    return process(args)
