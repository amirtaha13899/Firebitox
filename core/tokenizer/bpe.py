"""Byte-Pair Encoding tokenizer for Firebitox.

This tokenizer is implemented from scratch (no external tokenizer libraries).
It supports Persian and English text. Special tokens are included for chat.
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple


SPECIAL_TOKENS = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<unk>": 3,
    "<user>": 4,
    "<assistant>": 5,
    "<system>": 6,
    "<tool>": 7,
    "<sep>": 8,
}

class BPETokenizer:
    def __init__(self, vocab_size: int = 4096):
        self.vocab_size = vocab_size
        self.id_to_bytes = {}
        self.bytes_to_id = {}
        self.merges = {}
        self._init_base_vocab()

    def _init_base_vocab(self):
        for tok, tid in SPECIAL_TOKENS.items():
            b = tok.encode("utf-8")
            self.id_to_bytes[tid] = b
            self.bytes_to_id[b] = tid
        base_start = len(SPECIAL_TOKENS)
        for i in range(256):
            tid = base_start + i
            b = bytes([i])
            self.id_to_bytes[tid] = b
            self.bytes_to_id[b] = tid

    @property
    def n_special(self):
        return len(SPECIAL_TOKENS)

    def encode(self, text, add_bos=False, add_eos=False):
        data = text.encode("utf-8")
        ids = [self.bytes_to_id[bytes([b])] for b in data]
        ids = self._apply_merges(ids)
        if add_bos:
            ids = [SPECIAL_TOKENS["<bos>"]] + ids
        if add_eos:
            ids = ids + [SPECIAL_TOKENS["<eos>"]]
        return ids

    def _apply_merges(self, ids):
        changed = True
        while changed and len(ids) > 1:
            changed = False
            best_pair = None; best_idx = -1; best_new = None
            for i in range(len(ids)-1):
                pair = (ids[i], ids[i+1])
                if pair in self.merges:
                    newid = self.merges[pair]
                    if best_new is None or newid < best_new:
                        best_new = newid; best_pair = pair; best_idx = i
            if best_pair is not None:
                ids = ids[:best_idx] + [best_new] + ids[best_idx+2:]
                changed = True
        return ids

    def decode(self, ids):
        out = bytearray()
        for tid in ids:
            if tid in self.id_to_bytes:
                if tid in (0,1,2,3,4,5,6,7,8):
                    continue
                out.extend(self.id_to_bytes[tid])
        return out.decode("utf-8", errors="replace")

    def train(self, texts, verbose=True):
        corpus = []
        for t in texts:
            data = t.encode("utf-8")
            ids = [self.bytes_to_id[bytes([b])] for b in data]
            corpus.append(ids)
        current = len(self.id_to_bytes)
        target = self.vocab_size
        it = 0
        while current < target:
            pc = Counter()
            for seq in corpus:
                for i in range(len(seq)-1):
                    pc[(seq[i], seq[i+1])] += 1
            if not pc: break
            best_pair, best_count = pc.most_common(1)[0]
            if best_count < 2: break
            new_id = current
            new_bytes = self.id_to_bytes[best_pair[0]] + self.id_to_bytes[best_pair[1]]
            self.id_to_bytes[new_id] = new_bytes
            self.bytes_to_id[new_bytes] = new_id
            self.merges[best_pair] = new_id
            new_corpus = []
            for seq in corpus:
                ns = []; i = 0
                while i < len(seq):
                    if i < len(seq)-1 and (seq[i], seq[i+1]) == best_pair:
                        ns.append(new_id); i += 2
                    else:
                        ns.append(seq[i]); i += 1
                new_corpus.append(ns)
            corpus = new_corpus
            current += 1; it += 1
            if verbose and it % 50 == 0:
                print(f"merges={it} vocab={current}")
        if verbose:
            print(f"done vocab={len(self.id_to_bytes)} merges={len(self.merges)}")

    def save(self, path):
        import os, json
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {"vocab_size": self.vocab_size,
                "id_to_bytes": {str(k): v.hex() for k,v in self.id_to_bytes.items()},
                "merges": {f"{a},{b}": nid for (a,b),nid in self.merges.items()}}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        import json
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(vocab_size=data["vocab_size"])
        tok.id_to_bytes = {}; tok.bytes_to_id = {}; tok.merges = {}
        for k,v in data["id_to_bytes"].items():
            tid = int(k); b = bytes.fromhex(v)
            tok.id_to_bytes[tid] = b; tok.bytes_to_id[b] = tid
        for key,nid in data["merges"].items():
            a,b = key.split(",")
            tok.merges[(int(a),int(b))] = int(nid)
        return tok

    def vocab_len(self):
        return len(self.id_to_bytes)
