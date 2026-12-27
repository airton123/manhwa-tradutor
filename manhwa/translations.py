"""Validação por ID. Nunca associar traduções pela posição na resposta."""
import json
import logging

log = logging.getLogger("manhwa.api")
FIELDS = ("translation", "translated_text", "translatedText", "translated", "traducao", "tradução")


def parse_translations(content, requested):
    try:
        data = json.loads(content) if isinstance(content,str) else content
    except ValueError:
        log.warning("Resposta de tradução com JSON inválido")
        data = None
    if isinstance(data,dict):
        rows = data.get("items",data.get("translations"))
        if rows is None and "id" in data:
            rows = [data]
    else:
        rows = data
    if not isinstance(rows,list):
        rows = []
    expected = {item["id"] for item in requested}
    found = {}
    seen = set()
    issues = {}
    for row in rows:
        if not isinstance(row,dict):
            continue
        key = row.get("id")
        if not isinstance(key,str) or key not in expected:
            continue
        if key in seen:
            issues[key]="ID duplicado"
            found.pop(key,None)
            continue
        seen.add(key)
        values = {row[k].strip() for k in FIELDS if isinstance(row.get(k),str) and row[k].strip()}
        if len(values)!=1:
            issues[key]="traduções divergentes" if values else "tradução ausente, vazia ou inválida"
            continue
        found[key]=values.pop()
    for key in expected-seen:
        issues[key]="ID ausente"
    if issues:
        log.warning("Traduções incompletas: %s",issues)
    return {"items":[{"id":item["id"],"translation":found[item["id"]]}
                     for item in requested if item["id"] in found], "invalid":issues}
