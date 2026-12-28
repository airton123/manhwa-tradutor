"""Diagnóstico visual de uma página real, exibido no próprio Colab."""
import time
import tempfile
from pathlib import Path
from types import SimpleNamespace
from PIL import ImageDraw, ImageFont, Image
from IPython.display import display
from .core import process, request
from .cli import doctor
from .paint import LAMA_METHODS


def preview(path, detector="hybrid", lang="en", target="pt-BR", width=1440, upscale="lanczos",
            inpaint="ideogram",ocr_device="auto",ocr_batch_size=8,preload=True,detector_device="auto",
            translator="openrouter",translation_batch_size=20,preload_translator=False):
    path = Path(path)
    if path.suffix.lower() not in {".png",".jpg",".jpeg",".webp"}:
        raise ValueError("Escolha uma imagem individual para o teste.")
    if not 1<=ocr_batch_size<=32:
        raise ValueError("Use lotes de 1 a 32 recortes.")
    if not 1<=translation_batch_size<=100:
        raise ValueError("Use lotes de tradução de 1 a 100 falas.")
    if not doctor(path,inpaint,ocr_device,detector_device,translator):
        raise RuntimeError("Corrija os itens em FALHA antes de testar.")
    root = Path(tempfile.mkdtemp(prefix="manhwa-preview-"))
    print("Detector:",detector,"· idioma do OCR:",lang,"→",target)
    print("Arquivos do teste:", root)
    print("O teste envia somente textos ao OpenRouter e pode gerar cobrança.")
    if (preload and translator=="openrouter") or inpaint=="opencv" or inpaint in LAMA_METHODS:
        state = request("warmup",method=inpaint)
        print(inpaint,state.get("device",""),"pronto em",state["ms"],"ms")
    seen = set()

    def picture(image):
        small = image.copy()
        small.thumbnail((1000,2200), Image.Resampling.LANCZOS)
        display(small)

    def show(stage, image, info):
        if stage=="verify-ocr" and info.get("skipped"):
            print("OCR vazio. Revisão ortográfica ignorada. Confira o idioma de origem.")
            return
        seen.add(stage)
        if stage=="recognize":
            print(f"\nOCR · {info['device']} · lote de {info['batch_count']} recortes em {info['batch_ms']} ms")
        elif isinstance(info,dict):
            print(f"\n{stage} · {info.get('ms',0)} ms")
        if stage == "normalize":
            print(f"Página {info} → {image.size}")
            picture(image)
        elif stage == "detect":
            print(" · ".join(f"{name.upper()} em {dev}" for name,dev in info["devices"].items()))
            if info.get("fallback"):
                print("Detecção transferida para CPU:",info["fallback"])
            overlay = image.convert("RGBA")
            draw = ImageDraw.Draw(overlay,"RGBA")
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                                      max(14,image.width//55))
            boxes = info.get("bubbles",[])+info.get("texts",[])
            for i,item in enumerate(boxes,1):
                poly = item.get("polygon")
                color = (
                    "#00e2b5" if poly else "#2788ff" if item["classe"]=="bubble" else "#ff407c")
                if poly and len(poly)>2:
                    points = [tuple(p) for p in poly]
                    draw.polygon(points,fill=(0,226,181,65),outline=color,width=4)
                x,y,r,b = item["bbox"]
                if r<=x or b<=y:
                    continue
                draw.rectangle((x,y,r,b),outline=color,width=3)
                draw.text((x,y),f"{i} {item['classe']}",fill=color,font=font,
                          stroke_width=2,stroke_fill="black")
            print(detector, "· verde YOLO · azul balão RT-DETR · rosa texto")
            print(len(info["bubbles"]),"balões antes de unir duplicatas,",len(info["texts"]),"caixas de texto")
            if detector=="yolo":
                print("YOLO segmenta balões. O OCR lê os balões após a união das faixas.")
            picture(overlay.convert("RGB"))
        elif stage=="recognize":
            overlay=image.copy()
            for poly in info["polygons"]:
                if len(poly)>=3:
                    ImageDraw.Draw(overlay).polygon([tuple(p) for p in poly],outline="red",width=2)
            picture(overlay)
            print("OCR:",info["text"],"· confiança",round(info["confidence"],3))
        elif stage=="verify-ocr":
            print(info["status"],info["text"],info.get("reason",""))
            if info.get("aviso"):
                print(info["aviso"], info["escolhido"])
            picture(image)
        elif stage=="translate":
            print("\nTradução",translator,lang,"→",target)
            src,rows=info
            original={item["id"]:item["text"] for item in src}
            for row in rows:
                print(row["id"],original[row["id"]],"→",row["translation"])
        elif stage=="inpaint":
            crop,mask,size,used,ms=info
            print(f"\nInpaint · {used} · {ms} ms · original, máscara, fundo limpo")
            if size:
                print("Entrada do modelo",size)
            strip=Image.new("RGB",(3*crop.width,crop.height))
            for i,part in enumerate([crop,mask,image]):
                strip.paste(part,(i*crop.width,0))
            picture(strip)
        elif stage=="final":
            print("\nResultado final")
            picture(image)
            for item in info:
                if item.get("pendencia"):
                    print(item["id"],item["pendencia"])

    args = SimpleNamespace(input=path,work_dir=root/"job",output=root/"teste.cbz",
                           detector=detector,lang=lang,target=target,width=int(width),upscale=upscale,
                           inpaint=inpaint,ocr_device=ocr_device,ocr_batch_size=ocr_batch_size,
                           detector_device=detector_device,translator=translator,
                           translation_batch_size=translation_batch_size,preload_translator=preload_translator)
    started=time.monotonic()
    try:
        status=process(args,show)
    finally:
        print("\nResumo das chamadas em",round(time.monotonic()-started,1),"s")
        for stage in ("detect","recognize","verify-ocr","translate","inpaint","final"):
            print(stage,"OK" if stage in seen else "NÃO EXECUTADO")
    if "inpaint" not in seen:
        print("Teste incompleto. Escolha uma imagem com uma fala legível que caiba na região.")
    elif status:
        print("Há pendências no arquivo revisao.json.")
    print("Livro:",next(root.glob("*.cbz")))
