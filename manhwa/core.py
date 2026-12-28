import base64
import io
import json
import logging
import os
import re
import time
import hashlib
import zipfile
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter
from .api import ROUTES, PORTS

FONT = os.getenv("MANHWA_FONT", str(Path(__file__).parent / "fonts" / "KomikaText-Regular.ttf"))


def encode(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _oom_kills():
    try:
        events = Path("/sys/fs/cgroup/memory.events").read_text().splitlines()
        return int(dict(line.split() for line in events)["oom_kill"])
    except (OSError, KeyError, ValueError):
        return None


def _paint_failure(url, before):
    after = _oom_kills()
    try:
        live = requests.get(url + "/health", timeout=2).ok
    except requests.RequestException:
        live = False
    status = "A API responde ao diagnóstico." if live else "A API de inpaint não responde."
    if before is not None and after is not None and after > before:
        status += " O ambiente encerrou processo por falta de RAM durante a chamada."
    return status + " Consulte logs/inpaint.txt antes de repetir a célula 2."


def request(op, **data):
    service = next(k for k, ops in ROUTES.items() if op in ops)
    url = f"http://127.0.0.1:{PORTS[service]}"
    before = _oom_kills() if service == "paint" else None
    start = time.monotonic()
    logging.getLogger(__name__).debug("Iniciando %s %s", op, data.get("id", ""))
    try:
        response = requests.post(f"{url}/v1/{op}", json=data, timeout=(5, 1800))
    except requests.ConnectionError as exc:
        if service != "paint":
            raise
        raise RuntimeError(f"{op} · {exc} · {_paint_failure(url, before)}") from None
    if not response.ok:
        raise RuntimeError(f"{op}: {response.text[:600]}")
    result = response.json()
    logging.getLogger(__name__).debug("%s %dms %s", op, 1000*(time.monotonic()-start),
                  {k:v for k,v in result.items() if k != "image"})
    return result


def pages(path):
    if path.suffix.lower() != ".zip":
        yield path.name, Image.open(path)
        return
    with zipfile.ZipFile(path) as archive:
        entries = [e for e in archive.infolist() if not e.is_dir()
                   and not e.filename.startswith("__MACOSX/")
                   and Path(e.filename).suffix.lower() in (".jpg",".jpeg",".png",".webp")]
        if not entries or sum(e.file_size for e in entries) > 2**32:
            raise ValueError("ZIP vazio ou acima de 4 GiB descompactados")
        for e in sorted(entries, key=lambda e: [int(x) if x.isdigit() else x.casefold()
                                                for x in re.split(r"(\d+)", e.filename)]):
            with archive.open(e) as stream:
                yield e.filename, Image.open(stream)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def overlap(a,b):
    return area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])


def cropbox(b, im, pad):
    return [max(0,b[0]-pad),max(0,b[1]-pad),min(im.width,b[2]+pad),min(im.height,b[3]+pad)]


def quiet(*args):
    pass


def analyze(im, pid, lang, target, detector="hybrid", show=quiet, device="auto", batch_size=8,
            detector_device="auto"):
    bubbles, texts = [], []
    detections = []
    for y in range(0, im.height, 1600):
        tile = im.crop((0,y,im.width,min(y+2048,im.height)))
        raw = encode(tile)
        det = request("detect", image=raw, lang=lang, detector=detector,device=detector_device,id=pid)
        logging.info("Detector %s · y=%d · %s · %d ms",pid,y,det["devices"],det["ms"])
        if det.get("fallback"):
            logging.warning("Detector mudou para CPU: %s",det["fallback"])
        detections.append(dict(y=y,devices=det["devices"],ms=det["ms"],fallback=det.get("fallback")))
        show("detect", tile, det)
        for items, kind in [(det["bubbles"],"bubble"),(det["texts"],"text_bubble")]:
            for item in items:
                cls = item.get("classe",kind)
                group = bubbles if cls == "bubble" else texts
                x,t,r,d = map(round,item["bbox"])
                box = cropbox([x,max(0,t)+y,r,min(tile.height,d)+y],im,0)
                if area(box)<16:
                    continue
                old = next((a for a in group if overlap(a["bbox"],box) >
                            .7*min(area(a["bbox"]),area(box))),None)
                if old:
                    previous = (bool(old.get("polygon")),area(old["bbox"]))
                    candidate = (bool(item.get("polygon")),area(box))
                    if previous >= candidate:
                        continue
                    group.remove(old)
                group.append(dict(bbox=box, classe=cls, comentarios=[],
                                  polygon=[[u,v+y] for u,v in item.get("polygon",[])],
                                  source=item.get("source","rtdetr")))
        if y+tile.height == im.height:
            break
    for i,b in enumerate(bubbles):
        b["id"] = f"{pid}-b{i+1}"
        if not any(overlap(t["bbox"],b["bbox"])>.5*area(t["bbox"]) for t in texts):
            texts.append(dict(bbox=b["bbox"],classe="text_bubble",comentarios=["OCR do balão inteiro"]))
    texts.sort(key=lambda a:(a["bbox"][1],a["bbox"][0]))
    for i,a in enumerate(texts):
        box = a["bbox"]
        parent = max(bubbles,key=lambda b:overlap(box,b["bbox"]),default=None)
        parent_id = parent["id"] if parent and overlap(box,parent["bbox"])>.5*area(box) else None
        a.update(id=f"{pid}-t{i+1}", balao_id=parent_id, ordem=i+1)
        a["recorte"] = cropbox(box,im,12)
    for offset in range(0,len(texts),batch_size):
        chunk = texts[offset:offset+batch_size]
        items = [dict(id=a["id"],image=encode(im.crop(a["recorte"]))) for a in chunk]
        response = request("recognize-batch",items=items,lang=lang,device=device,batch_size=batch_size)
        logging.info("OCR %s · %s · %d recortes · %d ms",pid,response["device"],len(chunk),response["ms"])
        if response.get("fallback"):
            logging.warning("OCR em CPU · %s",response["fallback"])
        if [row["id"] for row in response["items"]] != [a["id"] for a in chunk]:
            raise ValueError("IDs do lote de OCR não correspondem aos recortes enviados")
        for a,row in zip(chunk,response["items"]):
            a["ocr"] = dict(row,device=response["device"],batch_ms=response["ms"],batch_count=len(chunk))
    for a in texts:
        region = a["recorte"]
        ocr = a["ocr"]
        show("recognize",im.crop(region),ocr)
        if ocr["text"].strip():
            verification = request("verify-ocr", text=ocr["text"], lang=lang, id=a["id"])
        else:
            verification = dict(status="uncertain",text="",reason="OCR vazio",skipped=True)
        original = ocr["text"].strip()
        revised = verification["text"].strip()
        chosen = revised or original
        if not chosen:
            a["pendencia"]="OCR vazio"
        elif verification["status"] == "uncertain" or not revised:
            source = "correção parcial" if chosen != original else "OCR original"
            a["aviso"] = f"Revisão incerta. Segue para tradução com {source}."
            logging.warning("%s · %s", a["id"], a["aviso"])
        a.update(ocr=ocr,recorte=region,verificacao=verification,texto_para_traducao=chosen)
        show("verify-ocr",im.crop(region),dict(verification, aviso=a.get("aviso"), escolhido=chosen))
    return dict(id=pid, baloes=bubbles, textos=texts, normalizada_px=im.size, deteccoes=detections)


def layout(text,w,h):
    target = None
    for size in range(min(70,h),11,-1):
        if target is not None and size > target:
            continue
        font = ImageFont.truetype(FONT,size)
        lines = []
        for word in text.split():
            if lines and font.getlength(lines[-1]+" "+word)<=w-6:
                lines[-1]+=" "+word
            else:
                lines.append(word)
        block = "\n".join(lines)
        bounds = ImageDraw.Draw(Image.new("L",(1,1))).multiline_textbbox(
            (0,0),block,font=font,align="center",stroke_width=1)
        if block and bounds[2]-bounds[0]<=w-4 and bounds[3]-bounds[1]<=h-4:
            if target is None:
                target = max(12, round(size * 0.8))
                if size > target:
                    continue
            return block,font,((w-bounds[2]-bounds[0])//2,(h-bounds[3]-bounds[1])//2)


def save_image(path, im):
    tmp = path.with_suffix(".tmp")
    im.save(tmp,format="PNG")
    tmp.replace(path)


def clean_region(im,a,job,show=quiet,method="ideogram"):
    """Retorna fundo e layout separados. A tradução não faz parte da chave do fundo."""
    x,y,r,b = a["bbox"]
    fitted = layout(a["traducao"],r-x,b-y)
    polys = a["ocr"].get("polygons")
    if not fitted or not polys:
        a["pendencia"]="Texto não cabe ou máscara ausente"
        return
    box = cropbox(a["bbox"],im,96)
    crop = im.crop(box)
    mask = Image.new("L",crop.size)
    ox,oy = a["recorte"][:2]
    for poly in polys:
        if len(poly)>=3:
            ImageDraw.Draw(mask).polygon([(int(u+ox-box[0]),int(v+oy-box[1])) for u,v in poly],255)
    mask = mask.filter(ImageFilter.MaxFilter(5))
    inside = (x-box[0], y-box[1], r-box[0], b-box[1])
    clipped = Image.new("L",crop.size)
    clipped.paste(mask.crop(inside),inside)
    mask = clipped
    if not mask.getbbox():
        a["pendencia"]="Máscara vazia"
        return
    cache = job/"fundos"
    cache.mkdir(exist_ok=True)
    digest = hashlib.sha256(f"{method}-v1".encode() + str((crop.size,inside)).encode() +
                            crop.tobytes() + mask.tobytes()).hexdigest()
    cached = cache/(digest+".png")
    if cached.exists():
        with Image.open(cached) as saved:
            if saved.size == (r-x,b-y):
                logging.info("%s · reutilizando fundo",a["id"])
                a["inpaint"] = {"mode":method,"cache":True}
                return saved.convert("RGB"), fitted
    result = request("inpaint", image=encode(crop),mask=encode(mask),id=a["id"],method=method)
    used = result.get("method","ideogram")
    if method!="ideogram" and "method" not in result:
        raise RuntimeError("API antiga. Reinicie os serviços para selecionar o inpaint.")
    a["inpaint"] = dict(mode=method,method=used,ms=result["ms"],cache=False)
    if result.get("device"):
        a["inpaint"]["device"] = result["device"]
    clean = Image.open(io.BytesIO(base64.b64decode(result["image"]))).convert("RGB")
    if clean.size != crop.size:
        raise ValueError("Inpaint alterou as dimensões")
    patch = Image.composite(clean,crop,mask).crop(inside)
    save_image(cached,patch)
    label = f"{used} · {result['device']}" if result.get("device") else used
    show("inpaint",clean,(crop,mask,result.get("model_size"),label,result["ms"]))
    return patch, fitted


def draw_translation(im,a,fitted):
    x,y = a["bbox"][:2]
    block,font,(dx,dy)=fitted
    ImageDraw.Draw(im).multiline_text((x+dx,y+dy),block,font=font,align="center",
                                      fill="black",stroke_fill="white",stroke_width=1)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def preload_inpaint(method):
    print(f"Preparando inpaint · {method}",flush=True)
    result=request("warmup",method=method)
    if result.get("method","ideogram") != method:
        raise RuntimeError("Reinicie as APIs para ativar o novo método.")
    device = f" · {result['device']} · {result['provider']}" if result.get("provider") else ""
    print(f"{method} pronto em {result['ms']/1000:.1f}s{device}")


def preload_translator(translator):
    if translator=="openrouter":
        print("OpenRouter é remoto. Nenhum modelo local para carregar.")
        return
    print(f"Preparando {translator} · acompanhe o download em logs/llm.txt",flush=True)
    request("paint-release")
    info=request("translator-warmup",translator=translator)
    state="já carregado" if info["reused"] else "carregado"
    print(f"{translator} {state} · {info['device']} · {info['vram_gib']} GiB · {info['ms']/1000:.1f}s",flush=True)


def process(args,show=quiet):
    from .jobs import finish
    start = time.monotonic()
    if getattr(args,"preload_translator",False) and args.translator!="openrouter":
        preload_translator(args.translator)
    job = args.work_dir
    job.mkdir(parents=True,exist_ok=True)
    chapter = dict(schema_version="1.1",origem=args.lang,destino=args.target,paginas=[],
                   translator=args.translator,translation_batch_size=args.translation_batch_size,
                   detector_device=args.detector_device,ocr_device=args.ocr_device,ocr_batch_size=args.ocr_batch_size,
                   detector=args.detector,upscale=args.upscale,largura=args.width,inpaint=args.inpaint,
                   entrada=str(args.input.resolve()),sha256=fingerprint(args.input),analisando=True)
    save(job/"capitulo.json",chapter)
    analyze_pages(job,chapter,args.input,show)
    return finish(job,chapter,args.output,show=show,start=start)


def analyze_pages(job,chapter,path,show=quiet):
    if chapter.get("translator","openrouter")!="openrouter":
        request("paint-release")
    try:
        _analyze_pages(job,chapter,path,show)
    finally:
        for service in ("detector","ocr"):
            try:
                request(service+"-release")
                logging.info("%s descarregado antes da etapa de inpaint",service)
            except (RuntimeError,requests.RequestException) as exc:
                logging.warning("Não foi possível confirmar liberação de %s: %s",service,exc)


def _analyze_pages(job,chapter,path,show):
    width = chapter["largura"]
    for i,(name,src) in enumerate(pages(path),1):
        if i <= len(chapter["paginas"]):
            continue
        pid=f"p{i:04}"
        logging.info("Página %s %s",pid,name)
        im=ImageOps.exif_transpose(src).convert("RGB")
        size=im.size
        if chapter["upscale"]=="realesrgan" and im.width < width:
            enhanced=request("upscale",image=encode(im))
            im=Image.open(io.BytesIO(base64.b64decode(enhanced["image"]))).convert("RGB")
        im=im.resize((width,max(1,round(im.height*width/im.width))),Image.Resampling.LANCZOS)
        show("normalize",im,size)
        save_image(job/f"{pid}.png",im)
        page=analyze(im,pid,chapter["origem"],chapter["destino"],chapter["detector"],show,
                     chapter.get("ocr_device","auto"),chapter.get("ocr_batch_size",8),
                     chapter.get("detector_device","auto"))
        page.update(original_px=size,arquivo=name)
        chapter["paginas"].append(page)
        save(job/"capitulo.json",chapter)
    texts=[a for p in chapter["paginas"] for a in p["textos"]]
    save(job/"baloes.json",[b for p in chapter["paginas"] for b in p["baloes"]])
    save(job/"textos.json",texts)
    chapter["analisando"]=False
    save(job/"capitulo.json",chapter)
