import os

import boto3
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.engine import DynamicTranslator
from src.models import MODEL_REGISTRY, diagnose_all_models, get_tagger
from src.utils import load_config, resolve_path

def hydrate_artifacts_from_s3(cfg: dict) -> None:
    s3_bucket = os.getenv("S3_BUCKET_NAME", "")
    if not s3_bucket:
        return
    s3_prefix = os.getenv("S3_ARTIFACTS_PREFIX", "conlang-translator/artifacts/production").strip("/")
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_prod"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=s3_bucket, Prefix=f"{s3_prefix}/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            dest_path = artifacts_dir / key[len(s3_prefix) + 1 :]
            if not dest_path.exists():
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(s3_bucket, key, str(dest_path))

cfg = load_config()
hydrate_artifacts_from_s3(cfg)

app = FastAPI(title="Conlang Translator API")
translator = DynamicTranslator(cfg["paths"]["languages_dir"], cfg["paths"]["english_rules"])
TAGGER_CACHE = {}

def get_cached_tagger(model_key: str):
    if model_key not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_key}")
    if model_key not in TAGGER_CACHE:
        TAGGER_CACHE[model_key] = get_tagger(cfg, model_key)
    return TAGGER_CACHE[model_key]

class TranslateRequest(BaseModel):
    text: str
    source_lang: str = cfg["translator"]["default_source"]
    target_lang: str = cfg["translator"]["default_target"]
    model_name: str = cfg["translator"]["active_model"]
    diag_mode: bool = False
    trace_mode: bool = False

@app.get("/api/meta")
def get_metadata():
    return {
        "languages": translator.available_languages(),
        "models": list(MODEL_REGISTRY.keys()),
        "display_names": {
            k: cfg["models"][k]["display_name"]
            for k in MODEL_REGISTRY.keys()
            if k in cfg.get("models", {})
        },
        "default_source": cfg["translator"]["default_source"],
        "default_target": cfg["translator"]["default_target"],
        "default_model": cfg["translator"]["active_model"],
    }

@app.post("/api/translate")
def translate_text(req: TranslateRequest):
    if not req.text.strip():
        return {"translation": "", "trace": [], "diagnostics": None}

    tagger, display_name = get_cached_tagger(req.model_name)
    translation_out = ""
    trace_rows = []
    diagnostics_payload = None

    if req.diag_mode:
        diag = diagnose_all_models(req.text, cfg)
        keys = list(diag.keys())
        if keys:
            model_summaries = []
            for k in keys:
                pred_fn = lambda s, _toks=diag[k]["tokens"]: _toks
                out = (
                    translator.translate(req.text, req.source_lang, req.target_lang, pred_fn)
                    if req.source_lang == "english"
                    else translator.translate(req.text, req.source_lang, req.target_lang, lambda _: [])
                )
                model_summaries.append({
                    "key": k,
                    "display_name": diag[k]["display_name"],
                    "latency_ms": round(diag[k]["latency_ms"], 2),
                    "translation": out,
                })

            base_tokens = diag[keys[0]]["tokens"]
            token_rows = []
            for idx, tok in enumerate(base_tokens):
                labels = {k: diag[k]["tokens"][idx]["label"] for k in keys}
                status = "AGREE" if len(set(labels.values())) == 1 else "DIFF"
                token_rows.append({"word": tok["word"], "labels": labels, "status": status})

            diagnostics_payload = {"models": model_summaries, "tokens": token_rows}
            active_match = next((m["translation"] for m in model_summaries if m["key"] == req.model_name), None)
            translation_out = active_match if active_match is not None else model_summaries[0]["translation"]

    if req.trace_mode:
        bridge = translator._con_to_eng(req.text, req.source_lang) if req.source_lang != "english" else req.text
        if req.target_lang == "english":
            translation_out = bridge
        else:
            res = translator._eng_to_con(bridge, req.target_lang, tagger, return_trace=True)
            if isinstance(res, tuple):
                trace_rows, translation_out = res

    if not req.diag_mode and not req.trace_mode:
        translation_out = translator.translate(req.text, req.source_lang, req.target_lang, tagger)

    return {
        "translation": translation_out,
        "model_display": display_name,
        "trace": trace_rows,
        "diagnostics": diagnostics_payload,
    }

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")
