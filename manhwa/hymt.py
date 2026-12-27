"""Tradutor local da API de LLM. Executado no ambiente Transformers 5 do Colab."""
import atexit
from collections import Counter
from html import escape, unescape
import json
import os
import re
from pathlib import Path
import socket
import subprocess
import sys

MODEL = "tencent/Hy-MT3-7B"
TRANSLATORS = ("openrouter","hy-mt3","hy-mt3-16bit")
TARGETS = {"pt-BR":"Brazilian Portuguese","pt":"Portuguese","en":"English",
           "es":"Spanish","fr":"French","de":"German","it":"Italian",
           "ja":"Japanese","ko":"Korean","zh":"Chinese"}
ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT/".venv-hymt/bin/python"
_active = None


def check(mode):
    if mode not in TRANSLATORS[1:]:
        raise ValueError("Tradutor local inválido")
    if not PYTHON.is_file():
        raise RuntimeError("Instale o HY-MT3 na célula 1B ou execute bash install.sh auto hy-mt3.")
    if not os.getenv("HF_TOKEN","").strip():
        raise RuntimeError("Configure HF_TOKEN e reinicie os serviços.")


def load(mode):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from huggingface_hub import snapshot_download
    if not torch.cuda.is_available():
        raise RuntimeError("HY-MT3 requer GPU CUDA.")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0]>=8 else torch.float16
    options = {}
    if mode=="hy-mt3":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    elif torch.cuda.mem_get_info()[0] < 17 * 2**30:
        raise RuntimeError("Menos de 17 GiB livres. Escolha hy-mt3 para usar 4 bits.")
    print(f"HY-MT3 · {mode} · {torch.cuda.get_device_name(0)} · {dtype} · preparando pesos",flush=True)
    folder = snapshot_download(repo_id=MODEL,token=os.environ["HF_TOKEN"].strip(),max_workers=4,
                               ignore_patterns=["imgs/*","*.md",".gitattributes"])
    tokenizer = AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder,local_files_only=True,dtype=dtype,device_map={"":0},**options).eval()
    print(f"HY-MT3 pronto · {torch.cuda.memory_allocated()/2**30:.2f} GiB",flush=True)
    return tokenizer,model


def translate_batch(tokenizer,model,items,target):
    import torch
    if len(items)==1:
        text=items[0]["text"].strip()
        instructions="Return only the translation, without explanations."
    else:
        text="\n".join(f"<s{i}>{escape(row['text'].strip(),quote=False)}</s{i}>"
                       for i,row in enumerate(items,1))
        instructions=("These are consecutive comic lines. Use the surrounding lines for context. "
                      "Keep each numbered opening and closing tag unchanged, in order. "
                      "Translate only the text inside each tag. Never merge or split lines. "
                      "Return only the tagged translations.")
    prompt=f"Translate the following text into {target}. {instructions}\n\n{text}"
    with torch.inference_mode():
        inputs = tokenizer.apply_chat_template([{"role":"user","content":prompt}],
            tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(model.device)
        size = inputs["input_ids"].shape[-1]
        if size>4096:
            if len(items)==1:
                return [],{items[0]["id"]:"Fala acima de 4096 tokens de entrada."}
            mid=len(items)//2
            left,errors=translate_batch(tokenizer,model,items[:mid],target)
            right,more=translate_batch(tokenizer,model,items[mid:],target)
            return left+right,{**errors,**more}
        print(f"HY-MT3 · {len(items)} falas · {size} tokens de entrada",flush=True)
        output = model.generate(**inputs,max_new_tokens=4096,do_sample=True,temperature=.7,
                                top_p=.6,top_k=20,repetition_penalty=1.05)
        tokens = output[0,size:]
        translated=tokenizer.decode(tokens,skip_special_tokens=True).strip()
    if len(items)==1:
        if len(tokens)>=4096 or not translated:
            return [],{items[0]["id"]:"Resposta vazia ou truncada"}
        return [dict(id=items[0]["id"],translation=translated)],{}
    # Só pares completos e únicos são aceitos. Uma tag omitida não desloca as falas.
    counts=Counter(re.findall(r"<s([0-9]+)>",translated))
    ends=Counter(re.findall(r"</s([0-9]+)>",translated))
    pairs=dict(re.findall(r"<s([0-9]+)>([^<>]*)</s\1>",translated))
    rows,invalid=[],{}
    for i,item in enumerate(items,1):
        tag=str(i)
        value=unescape(pairs.get(tag,"")).strip()
        if not value or counts[tag]!=1 or ends[tag]!=1:
            invalid[item["id"]]="Marcador ausente, duplicado ou incompleto"
        else:
            rows.append(dict(id=item["id"],translation=value))
    return rows,invalid


def serve(fd,mode):
    with socket.socket(fileno=fd) as sock, sock.makefile("rb") as stream:
        engine = None
        for line in stream:
            try:
                data = json.loads(line)
                if data.get("probe") or data.get("warmup"):
                    import torch, transformers, accelerate
                    if mode=="hy-mt3":
                        import bitsandbytes
                    if not torch.cuda.is_available():
                        raise RuntimeError("CUDA indisponível para HY-MT3")
                    reused = engine is not None
                    if data.get("warmup") and not reused:
                        engine = load(mode)
                    result = dict(device=torch.cuda.get_device_name(0),model=MODEL,provider=mode,
                                  loaded=engine is not None,reused=reused,
                                  vram_gib=round(torch.cuda.memory_allocated()/2**30,2))
                else:
                    if engine is None:
                        engine = load(mode)
                    rows,invalid = translate_batch(*engine,data["items"],TARGETS[data["target"]])
                    result = dict(items=rows,invalid=invalid,model=MODEL,provider=mode)
            except Exception as exc:
                result = {"error":f"{type(exc).__name__}: {str(exc)[:400]}"}
            sock.sendall(json.dumps(result).encode()+b"\n")


class Translator:
    def __init__(self,mode):
        self.mode=mode
        self.preloaded=False
        self.sock,child=socket.socketpair()
        self.sock.settimeout(1700)
        self.stream=self.sock.makefile("rb")
        env=os.environ.copy()
        env.pop("OPENROUTER_API_KEY",None)
        with child:
            self.process=subprocess.Popen([str(PYTHON),"-m","manhwa.hymt",str(child.fileno()),mode],
                                          cwd=ROOT,env=env,pass_fds=(child.fileno(),))

    def call(self,data):
        self.sock.sendall(json.dumps(data).encode()+b"\n")
        line=self.stream.readline()
        if not line:
            raise RuntimeError("HY-MT3 encerrou. Confira logs/llm.txt e a memória da GPU.")
        result=json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def close(self):
        self.stream.close()
        self.sock.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def release():
    global _active
    if _active is not None:
        _active.close()
        _active=None
    return {"released":True}


def run(operation,data):
    global _active
    if operation=="translator-release":
        if (data.get("keep_preloaded") and _active is not None and _active.preloaded
                and _active.process.poll() is None):
            return {"released":False,"loaded":True}
        return release()
    mode=data["translator"]
    check(mode)
    if _active is not None and _active.process.poll() is not None:
        release()
    if operation=="translator-status":
        if _active is not None and _active.mode==mode:
            return _active.call({"probe":True})
        probe=Translator(mode)
        try:
            return probe.call({"probe":True})
        finally:
            probe.close()
    if operation!="translator-warmup" and (operation!="translate" or data["target"] not in TARGETS):
        raise ValueError("Operação ou destino não suportado pelo HY-MT3")
    if _active is None or _active.mode!=mode:
        release()
        _active=Translator(mode)
    try:
        if operation=="translator-warmup":
            info=_active.call({"warmup":True})
            _active.preloaded=True
            return info
        return _active.call({"items":data["items"],"target":data["target"]})
    except Exception:
        release()
        raise


if __name__=="__main__":
    serve(int(sys.argv[1]),sys.argv[2])
else:
    atexit.register(release)
