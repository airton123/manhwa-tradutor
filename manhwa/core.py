import base64
import io
import json
import logging
import os
import re
import time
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


def request(op, **data):
    port = next(PORTS[k] for k, ops in ROUTES.items() if op in ops)
    start = time.monotonic()
    logging.debug("Iniciando %s %s", op, data.get("id", ""))
    response = requests.post(f"http://127.0.0.1:{port}/v1/{op}", json=data, timeout=(5, 1800))
    if not response.ok:
        raise RuntimeError(f"{op}: {response.text[:600]}")
    result = response.json()
    logging.debug("%s %dms %s", op, 1000*(time.monotonic()-start),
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


def analyze(im, pid, lang, target, detector="hybrid", show=quiet):
    bubbles, texts = [], []
    for y in range(0, im.height, 1600):
        tile = im.crop((0,y,im.width,min(y+2048,im.height)))
        raw = encode(tile)
        det = request("detect", image=raw, lang=lang, detector=detector)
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
        region = cropbox(box,im,12)
        raw = encode(im.crop(region))
        ocr = request("recognize", image=raw, lang=lang, id=a["id"])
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
    return dict(id=pid, baloes=bubbles, textos=texts, normalizada_px=im.size)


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


def render(im,a,show=quiet):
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
    result = request("inpaint", image=encode(crop),mask=encode(mask),id=a["id"])
    clean = Image.open(io.BytesIO(base64.b64decode(result["image"]))).convert("RGB")
    if clean.size != crop.size:
        raise ValueError("Inpaint alterou as dimensões")
    im.paste(clean,box,mask)
    show("inpaint",clean,(crop,mask,result.get("model_size")))
    block,font,(dx,dy)=fitted
    ImageDraw.Draw(im).multiline_text((x+dx,y+dy),block,font=font,align="center",
                                      fill="black",stroke_fill="white",stroke_width=1)


def process(args,show=quiet):
    start = time.monotonic()
    job = args.work_dir
    job.mkdir(parents=True,exist_ok=True)
    chapter = dict(schema_version="1.0",origem=args.lang,destino=args.target,paginas=[],
                   detector=args.detector,upscale=args.upscale)
    for i,(name,src) in enumerate(pages(args.input),1):
        pid=f"p{i:04}"
        logging.info("Página %s %s",pid,name)
        im=ImageOps.exif_transpose(src).convert("RGB")
        size=im.size
        if args.upscale=="realesrgan" and im.width < args.width:
            enhanced=request("upscale",image=encode(im))
            im=Image.open(io.BytesIO(base64.b64decode(enhanced["image"]))).convert("RGB")
        im=im.resize((args.width,max(1,round(im.height*args.width/im.width))),Image.Resampling.LANCZOS)
        show("normalize",im,size)
        im.save(job/f"{pid}.png")
        page=analyze(im,pid,args.lang,args.target,args.detector,show)
        page.update(original_px=size,arquivo=name)
        chapter["paginas"].append(page)
        save(job/"capitulo.json",chapter)
    texts=[a for p in chapter["paginas"] for a in p["textos"]]
    save(job/"baloes.json",[b for p in chapter["paginas"] for b in p["baloes"]])
    save(job/"textos.json",texts)
    items=[dict(id=a["id"],text=a["texto_para_traducao"]) for a in texts if a["texto_para_traducao"]]
    save(job/"traducao.entrada.json",items)
    translations={}
    for i in range(0,len(items),100):
        batch=items[i:i+100]
        rows=request("translate",lang=args.lang,target=args.target,items=batch)["items"]
        if len(rows)!=len(batch) or {r["id"] for r in rows}!={r["id"] for r in batch}:
            raise ValueError("IDs de tradução inválidos")
        translations.update({r["id"]:r["translation"].strip() for r in rows})
        show("translate",None,(batch,rows))
    save(job/"traducao.saida.json",translations)
    for a in texts:
        a["traducao"]=translations.get(a["id"],"")
        if not a["traducao"]:
            a.setdefault("pendencia","Tradução vazia")
    save(job/"capitulo.json",chapter)
    outputs=[]
    for p in chapter["paginas"]:
        im=Image.open(job/(p["id"]+".png")).convert("RGB")
        for a in p["textos"]:
            if "pendencia" not in a:
                render(im,a,show)
        show("final",im,p["textos"])
        outputs.append(job/(p["id"]+"-final.png"))
        im.save(outputs[-1])
        save(job/"capitulo.json",chapter)
    pending=[a for a in texts if "pendencia" in a]
    save(job/"revisao.json",pending)
    save(job/"avisos.json",[a for a in texts if "aviso" in a])
    dest=args.output
    if pending:
        dest=dest.with_suffix(".preview.cbz")
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp = dest.with_suffix(".cbz.partial")
    with temp.open("xb") as stream:
        with zipfile.ZipFile(stream,"w") as book:
            for i,path in enumerate(outputs,1):
                book.write(path,f"{i:04}.png")
    temp.rename(dest)
    logging.info("%s | pendências=%d | total=%.1fs",dest,len(pending),time.monotonic()-start)
    return 3 if pending else 0
