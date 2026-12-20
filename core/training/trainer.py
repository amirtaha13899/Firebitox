"""Training engine for Firebitox."""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional, Callable, Dict

import torch
from torch.utils.data import Dataset, DataLoader

from core.model.transformer import FirebitoxLM, ModelConfig
from core.tokenizer.bpe import BPETokenizer


class TextDataset(Dataset):
    def __init__(self, token_ids, seq_len):
        self.ids = token_ids
        self.seq_len = seq_len

    def __len__(self):
        return max(0, (len(self.ids) - 1) // self.seq_len)

    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = torch.tensor(self.ids[start:start + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.ids[start + 1:start + self.seq_len + 1], dtype=torch.long)
        return x, y


class Trainer:
    def __init__(self, model, tokenizer, lr=3e-4, weight_decay=0.01, device="cpu", checkpoint_dir="checkpoints"):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.history = []
        self.global_step = 0

    def prepare_data(self, texts, seq_len=128):
        all_ids = []
        for t in texts:
            ids = self.tokenizer.encode(t, add_bos=True, add_eos=True)
            all_ids.extend(ids)
        return TextDataset(all_ids, seq_len)

    def train(self, texts, epochs=1, batch_size=4, seq_len=128, grad_accum=1, log_every=10, save_every=1, on_log=None):
        dataset = self.prepare_data(texts, seq_len)
        if len(dataset) == 0:
            raise ValueError("Dataset too small")
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        self.model.train()
        for epoch in range(epochs):
            t0 = time.time()
            running = 0.0; n = 0
            for bi, (x, y) in enumerate(loader):
                x = x.to(self.device); y = y.to(self.device)
                _, loss, _ = self.model(x, targets=y)
                loss = loss / grad_accum
                loss.backward()
                if (bi + 1) % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step(); self.optimizer.zero_grad()
                    self.global_step += 1
                running += loss.item() * grad_accum; n += 1
                if (bi + 1) % log_every == 0:
                    print(f"epoch {epoch+1} step {bi+1}/{len(loader)} loss={running/n:.4f}")
                    if on_log:
                        on_log({"epoch": epoch+1, "step": bi+1, "loss": running/n})
            epoch_loss = running / max(n, 1)
            self.history.append({"epoch": epoch+1, "loss": epoch_loss, "time": time.time()-t0})
            print(f"epoch {epoch+1} done loss={epoch_loss:.4f}")
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(epoch + 1)
        return self.history

    def save_checkpoint(self, epoch, tag=""):
        name = f"checkpoint_epoch{epoch}{('_'+tag) if tag else ''}.pt"
        path = os.path.join(self.checkpoint_dir, name)
        self.model.save(path, extra={"epoch": epoch, "history": self.history, "global_step": self.global_step})
        self.model.save(os.path.join(self.checkpoint_dir, "latest.pt"), extra={"epoch": epoch, "history": self.history, "global_step": self.global_step})
        with open(os.path.join(self.checkpoint_dir, "history.json"), "w") as f:
            json.dump(self.history, f, indent=2)

    def load_checkpoint(self, path):
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["state_dict"])
        extra = payload.get("extra", {})
        self.history = extra.get("history", self.history)
        self.global_step = extra.get("global_step", self.global_step)
