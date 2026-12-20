from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.tokenizer.bpe import BPETokenizer
from core.model.transformer import FirebitoxLM
from core.inference.engine import InferenceEngine

CKPT_DIR = os.environ.get("FIREBITOX_CKPT", "checkpoints")
app = FastAPI(title="Firebitox API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

_engine = None
_model_info = {}

def load_model():
    global _engine, _model_info
    tok_path = os.path.join(CKPT_DIR, "tokenizer.json")
    model_path = os.path.join(CKPT_DIR, "model_final.pt")
    if not (os.path.exists(tok_path) and os.path.exists(model_path)):
        print("[backend] checkpoint not found")
        return
    tok = BPETokenizer.load(tok_path)
    m = FirebitoxLM.load(model_path)
    _engine = InferenceEngine(m, tok)
    _model_info = {"vocab_size": tok.vocab_len(), "params": m.num_params(),
                   "d_model": m.cfg.d_model, "n_layers": m.cfg.n_layers,
                   "n_heads": m.cfg.n_heads, "max_seq_len": m.cfg.max_seq_len}

@app.on_event("startup")
def startup():
    load_model()

class ChatMessage(BaseModel):
    role: str; content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 128
    temperature: float = 0.8
    system: Optional[str] = None

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _engine is not None}

@app.get("/model/info")
def model_info():
    if _engine is None:
        raise HTTPException(503, "model not loaded")
    return _model_info

@app.post("/chat")
def chat(req: ChatRequest):
    if _engine is None:
        raise HTTPException(503, "model not loaded")
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    reply = _engine.chat(msgs, max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature, top_k=req.top_k, top_p=req.top_p)
    return {"reply": reply}

@app.post("/generate")
def generate(req: GenerateRequest):
    if _engine is None:
        raise HTTPException(503, "model not loaded")
    reply = _engine.generate_text(req.prompt, max_new_tokens=req.max_new_tokens,
                                 temperature=req.temperature, system=req.system)
    return {"text": reply}
