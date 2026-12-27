"""Retomada por página, lote de tradução e região de inpaint."""
import json
import logging
import re
import time
import zipfile
import requests
from collections import Counter
from pathlib import Path

from PIL import Image, ImageChops
from .core import (analyze_pages, clean_region, draw_translation, fingerprint,
                   overlap, quiet, request, save, save_image)
from .translations import parse_translations


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def source(a):
    return (a.get("texto_para_traducao") or a.get("verificacao",{}).get("text")
            or a["ocr"]["text"]).strip()


def translate(job, chapter, texts, show):
    items = [dict(id=a["id"],text=source(a)) for a in texts if source(a)]
    save(job/"traducao.entrada.json",items)
    by_id = {a["id"]:a for a in texts}
    todo = [row for row in items if by_id[row["id"]].get("retraduzir")
            or "traducao" not in by_id[row["id"]]]
    translator=chapter.get("translator","openrouter")
    if not todo:
        if translator!="openrouter" and chapter.get("inpaint")!="opencv":
            # Uma correção manual pode precisar do Ideogram sem passar pela tradução.
            try:
                request("translator-release")
            except (requests.RequestException,RuntimeError) as exc:
                logging.warning("Não foi possível confirmar liberação do tradutor: %s",exc)
        return
    limit=chapter.get("translation_batch_size",20)
    if not 1<=limit<=100:
        raise ValueError("Use lotes de tradução de 1 a 100 falas.")
    if translator!="openrouter":
        request("paint-release")
        logging.info("Tradutor local selecionado: %s",translator)
    try:
        translate_batches(job,chapter,texts,show,by_id,todo,translator,limit)
    finally:
        if translator!="openrouter":
            state=request("translator-release",keep_preloaded=chapter.get("inpaint")=="opencv")
            logging.info("HY-MT3 descarregado antes do inpaint" if state["released"]
                         else "HY-MT3 mantido na GPU para o próximo capítulo")


def translate_batches(job,chapter,texts,show,by_id,todo,translator,limit):
    for attempt,size in enumerate((limit,min(5,limit),1),1):
        if not todo:
            break
        retry = []
        for i in range(0,len(todo),size):
            batch = todo[i:i+size]
            logging.info("Traduzindo %d falas a partir de %s · tentativa %d/3",
                         len(batch),batch[0]["id"],attempt)
            response = request("translate",lang=chapter["origem"],target=chapter["destino"],
                               items=batch,translator=translator)
            logging.info("Tradução · %s · %d falas · %d ms",translator,len(batch),response["ms"])
            parsed = parse_translations(response,batch)
            rows = parsed["items"]
            for row in rows:
                a = by_id[row["id"]]
                a["traducao"] = row["translation"]
                a["tradutor"] = translator
                a.pop("retraduzir",None)
                a.pop("erro_traducao",None)
                a["renderizar"] = True
            for item in batch:
                key=item["id"]
                if key not in parsed["invalid"]:
                    continue
                reason=response.get("invalid",{}).get(key,parsed["invalid"][key])
                logging.warning("Tradução %s · %s · tentativa %d/3",key,reason,attempt)
                if attempt<3:
                    retry.append(item)
                    continue
                a=by_id[key]
                a.pop("retraduzir",None)
                a.setdefault("traducao","")
                a["erro_traducao"]=f"Falha após 3 tentativas: {reason}"
                a["pendencia"]=a["erro_traducao"]
                a["renderizar"]=True
            save(job/"capitulo.json",chapter)
            save(job/"traducao.saida.json",{a["id"]:a["traducao"] for a in texts if a.get("traducao")})
            show("translate",None,(batch,rows))
        todo=retry


def compose(job, page, show, method, counts, timings):
    pid = page["id"]
    final = job/f"{pid}-final.png"
    texts = page["textos"]
    selected = [a for a in texts if a.get("renderizar")]
    if final.exists() and not selected and not page.get("renderizar"):
        logging.info("%s · página final preservada",pid)
        return final
    if not final.exists() or page.get("renderizar"):
        selected = list(texts)
    # Se duas caixas se cruzam, redesenhar juntas para preservar as letras vizinhas.
    for a in selected:
        for other in texts:
            if other not in selected and overlap(a["bbox"],other["bbox"]):
                selected.append(other)
    full = len(selected)==len(texts)
    logging.info("%s · preparando %d de %d regiões",pid,len(selected),len(texts))
    with Image.open(job/f"{pid}.png") as original:
        im = original.convert("RGB")
    if full:
        canvas = im.copy()
    else:
        with Image.open(final) as old:
            canvas = old.convert("RGB")
        if canvas.size != im.size:
            raise ValueError(f"Dimensões incompatíveis na página {pid}")
        for a in selected:
            canvas.paste(im.crop(a["bbox"]),a["bbox"])
    drawings = []
    for a in selected:
        a.pop("pendencia",None)
        if a.get("erro_traducao"):
            a["pendencia"]=a["erro_traducao"]
        if not a.get("traducao","").strip():
            a.setdefault("pendencia","Tradução vazia" if source(a) else "OCR vazio")
            continue
        result = clean_region(im,a,job,show,method)
        if result:
            info = a["inpaint"]
            engine = "cache" if info["cache"] else info["method"]
            counts[engine] += 1
            timings[engine] += info.get("ms",0)
            patch,fitted = result
            # União das limpezas, mantendo pixels já limpos em caixas sobrepostas.
            diff = ImageChops.difference(patch,im.crop(a["bbox"]))
            red,green,blue = diff.split()
            changed = ImageChops.lighter(red,ImageChops.lighter(green,blue))
            canvas.paste(patch,a["bbox"],changed.point(lambda v: 255 if v else 0))
            drawings.append((a,fitted))
    clean = job/f"{pid}-clean.png"
    if full:
        save_image(clean,canvas)
    elif clean.exists():
        with Image.open(clean) as old:
            background=old.convert("RGB")
        for a in selected:
            background.paste(canvas.crop(a["bbox"]),a["bbox"])
        save_image(clean,background)
    for a,fitted in drawings:
        draw_translation(canvas,a,fitted)
    save_image(final,canvas)
    show("final",canvas,texts)
    for a in selected:
        a.pop("renderizar",None)
        a["traducao_renderizada"] = a.get("traducao","")
    page.pop("renderizar",None)
    return final


def finish(job,chapter,dest,show=quiet,start=None):
    start = start or time.monotonic()
    texts=[a for p in chapter["paginas"] for a in p["textos"]]
    translate(job,chapter,texts,show)
    save(job/"traducao.saida.json",{a["id"]:a.get("traducao","") for a in texts})
    outputs=[]
    counts, timings = Counter(), Counter()
    for p in chapter["paginas"]:
        outputs.append(compose(job,p,show,chapter.get("inpaint","ideogram"),counts,timings))
        save(job/"capitulo.json",chapter)
    for engine,count in counts.items():
        logging.info("Inpaint %s · %d regiões · %.2fs na API",engine,count,timings[engine]/1000)
    pending=[a for a in texts if a.get("pendencia")]
    save(job/"textos.json",texts)
    save(job/"revisao.json",pending)
    save(job/"avisos.json",[a for a in texts if "aviso" in a])
    if pending:
        dest=dest.with_suffix(".preview.cbz")
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_name(f".{dest.name}.{time.time_ns()}.partial")
    with zipfile.ZipFile(temp,"x") as book:
        for i,path in enumerate(outputs,1):
            book.write(path,f"{i:04}.png")
    if dest.exists():
        raise FileExistsError(dest)
    temp.rename(dest)
    logging.info("%s | pendências=%d | total=%.1fs",dest,len(pending),time.monotonic()-start)
    return 3 if pending else 0


def list_jobs(root, page=None):
    if page is None:
        files = sorted(root.glob("*/capitulo.json"),key=lambda f:f.stat().st_mtime,reverse=True)
        if not files:
            raise ValueError(f"Nenhum trabalho encontrado em {root}")
        for file in files:
            chapter=read(file)
            pages=chapter["paginas"]
            name=chapter.get("entrada") or (pages[0].get("arquivo") if pages else "")
            print(f"{file.parent} | {len(pages)} páginas | {name}")
        return
    pages=read(root/"capitulo.json")["paginas"]
    if not 1<=page<=len(pages):
        raise ValueError(f"Página fora do intervalo 1–{len(pages)}")
    for a in pages[page-1]["textos"]:
        print(a["id"],source(a),"→",a.get("traducao",""),a.get("pendencia",""))


def recover(args):
    job = args.job
    path = job/"capitulo.json"
    chapter = read(path)
    if getattr(args,"translator",None):
        chapter["translator"]=args.translator
    if getattr(args,"translation_batch_size",None):
        chapter["translation_batch_size"]=args.translation_batch_size
    stamp = str(time.time_ns())
    dest = args.output or job/f"corrigido-{stamp}.cbz"
    if dest.exists() or dest.with_suffix(".preview.cbz").exists():
        raise ValueError("Escolha uma saída nova. O livro anterior será preservado.")
    if chapter.get("analisando"):
        if args.cmd!="resume":
            raise ValueError("A análise está incompleta. Execute resume primeiro.")
        src = args.input or Path(chapter["entrada"])
        if fingerprint(src)!=chapter["sha256"]:
            raise ValueError("O arquivo difere da entrada original.")
        if args.detector_device:
            chapter["detector_device"]=args.detector_device
        if args.ocr_device:
            chapter["ocr_device"]=args.ocr_device
        if args.ocr_batch_size:
            chapter["ocr_batch_size"]=args.ocr_batch_size
        analyze_pages(job,chapter,src)
    pages=chapter["paginas"]
    if not pages or any(not re.fullmatch(r"p[0-9]+",p["id"]) for p in pages):
        raise ValueError("Manifesto de páginas inválido")
    if chapter.get("schema_version")=="1.0" and not (job/"textos.json").exists():
        raise ValueError("Análise antiga incompleta. Não é possível garantir a ordem de todas as páginas.")
    texts=[a for p in pages for a in p["textos"]]
    if args.cmd!="resume" and any((source(a) and "traducao" not in a) or a.get("retraduzir")
                                  for a in texts):
        raise ValueError("Tradução interrompida. Execute resume primeiro.")
    region = args.region
    page = args.page
    if page is not None and not 1<=page<=len(pages):
        raise ValueError(f"Página fora do intervalo 1–{len(pages)}")
    if region is not None and not any(a["id"]==region for a in texts):
        raise ValueError(f"Região desconhecida: {region}")
    if args.text is not None and (not region or not args.text.strip()):
        raise ValueError("Use --text com --region e uma tradução não vazia.")
    edits = read(args.translations) if args.translations else {}
    if not isinstance(edits,dict) or set(edits)-{a["id"] for a in texts} or any(
            not isinstance(v,str) for v in edits.values()):
        raise ValueError("Esperado JSON com IDs existentes e traduções em texto.")
    backup = job/"historico"/stamp
    backup.mkdir(parents=True)
    save(backup/"capitulo.json",read(path))
    if args.inpaint:
        chapter["inpaint"] = args.inpaint
    previous = {}
    if (job/"traducao.saida.json").exists():
        previous = read(job/"traducao.saida.json")
        save(backup/"traducao.saida.json",previous)
    mode = args.from_stage
    for n,p in enumerate(pages,1):
        if page is not None and page!=n:
            continue
        if mode=="render" and not region and not args.translations:
            p["renderizar"]=True
        for a in p["textos"]:
            if region and a["id"]!=region:
                continue
            if args.translations:
                if a["id"] not in edits or edits[a["id"]]==a.get("traducao"):
                    continue
                a["traducao"]=edits[a["id"]].strip()
                a["tradutor"]="manual"
                a.pop("erro_traducao",None)
            elif args.text is not None:
                a["traducao"]=args.text.strip()
                a["tradutor"]="manual"
                a.pop("erro_traducao",None)
            elif mode=="translate" or (mode=="auto" and a.get("erro_traducao")):
                if source(a):
                    a["retraduzir"]=True
                elif region:
                    raise ValueError("OCR vazio. Use --text para fornecer a tradução.")
                else:
                    continue
            elif mode=="auto" and a.get("traducao_renderizada",previous.get(a["id"],a.get("traducao")))==a.get("traducao"):
                continue
            a["renderizar"]=True
    save(path,chapter)
    return finish(job,chapter,dest)
