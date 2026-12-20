"""Export Firebitox model + tokenizer to JSON for JS inference."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from core.tokenizer.bpe import BPETokenizer
from core.model.transformer import FirebitoxLM

CKPT = os.environ.get("FIREBITOX_CKPT", "checkpoints")
tok = BPETokenizer.load(os.path.join(CKPT, "tokenizer.json"))
m = FirebitoxLM.load(os.path.join(CKPT, "model_final.pt"))
cfg = m.cfg

# Export weights as nested arrays
sd = m.state_dict()
weights = {}
for k, v in sd.items():
    weights[k] = v.detach().cpu().tolist()

out = {
    "config": cfg.to_dict(),
    "weights": weights,
    "tokenizer": {
        "vocab_size": tok.vocab_size,
        "id_to_bytes": {str(k): v.hex() for k, v in tok.id_to_bytes.items()},
        "merges": {f"{a},{b}": nid for (a, b), nid in tok.merges.items()},
    },
}
os.makedirs("deploy/assets", exist_ok=True)
with open("deploy/assets/model.json", "w") as f:
    json.dump(out, f)
print("exported, size:", os.path.getsize("deploy/assets/model.json"), "bytes")
print("vocab", tok.vocab_len(), "params", m.num_params())
