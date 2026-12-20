"""Train Firebitox model from scratch."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.tokenizer.bpe import BPETokenizer
from core.model.transformer import FirebitoxLM, ModelConfig
from core.training.trainer import Trainer


def load_texts(path):
    texts = []
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "text" in obj:
                        texts.append(obj["text"])
                except Exception:
                    pass
    else:
        with open(path, encoding="utf-8") as f:
            texts = [l.strip() for l in f if l.strip()]
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/train_sample.jsonl")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=2048)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    texts = load_texts(args.data)
    print(f"loaded {len(texts)} texts")

    print("Training tokenizer...")
    tok = BPETokenizer(vocab_size=args.vocab)
    tok.train(texts, verbose=True)
    os.makedirs(args.out, exist_ok=True)
    tok.save(os.path.join(args.out, "tokenizer.json"))

    cfg = ModelConfig(
        vocab_size=tok.vocab_len(),
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        d_ff=args.d_model * 4,
        max_seq_len=args.seq_len * 2,
        dropout=0.1,
    )
    model = FirebitoxLM(cfg)
    print(f"model params: {model.num_params():,}")

    trainer = Trainer(model, tok, lr=3e-4, checkpoint_dir=args.out)
    trainer.train(texts, epochs=args.epochs, batch_size=args.batch, seq_len=args.seq_len, log_every=5)

    model.save(os.path.join(args.out, "model_final.pt"), config=cfg)
    print("DONE")


if __name__ == "__main__":
    main()
