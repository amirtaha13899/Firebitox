"""Inference engine for Firebitox."""
from __future__ import annotations

from typing import List, Dict, Optional

import torch

from core.model.transformer import FirebitoxLM
from core.tokenizer.bpe import BPETokenizer, SPECIAL_TOKENS


class InferenceEngine:
    def __init__(self, model, tokenizer, device="cpu"):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device

    def generate_text(self, prompt, max_new_tokens=128, temperature=0.8, top_k=40, top_p=0.9, system=None):
        full = ""
        if system:
            full += f"<system>{system}</system>\n"
        full += f"<user>{prompt}</user>\n<assistant>"
        ids = self.tokenizer.encode(full, add_bos=True)
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature,
                                 top_k=top_k, top_p=top_p, eos_id=SPECIAL_TOKENS["<eos>"])
        new_ids = out[0, len(ids):].tolist()
        if SPECIAL_TOKENS["<eos>"] in new_ids:
            new_ids = new_ids[:new_ids.index(SPECIAL_TOKENS["<eos>"])]
        text = self.tokenizer.decode(new_ids)
        text = text.replace("<assistant>", "").replace("<user>", "").strip()
        return text

    def chat(self, messages, max_new_tokens=128, **gen_kwargs):
        full = ""
        for m in messages:
            role = m["role"]; content = m["content"]
            if role == "system":
                full += f"<system>{content}</system>\n"
            elif role == "user":
                full += f"<user>{content}</user>\n"
            elif role == "assistant":
                full += f"<assistant>{content}</assistant>\n"
        full += "<assistant>"
        ids = self.tokenizer.encode(full, add_bos=True)
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(idx, max_new_tokens=max_new_tokens, eos_id=SPECIAL_TOKENS["<eos>"], **gen_kwargs)
        new_ids = out[0, len(ids):].tolist()
        if SPECIAL_TOKENS["<eos>"] in new_ids:
            new_ids = new_ids[:new_ids.index(SPECIAL_TOKENS["<eos>"])]
        text = self.tokenizer.decode(new_ids)
        text = text.replace("<assistant>", "").strip()
        return text
