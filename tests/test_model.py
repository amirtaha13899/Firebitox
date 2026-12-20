import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from core.tokenizer.bpe import BPETokenizer
from core.model.transformer import FirebitoxLM


def test_tokenizer_roundtrip():
    tok = BPETokenizer(vocab_size=512)
    tok.train(["hello world " * 5], verbose=False)
    for t in ["hello", "world"]:
        ids = tok.encode(t)
        assert len(ids) > 0
    print("tokenizer ok", tok.vocab_len())


def test_model_forward():
    tok = BPETokenizer(vocab_size=256)
    tok.train(["hello world " * 10], verbose=False)
    from core.model.transformer import ModelConfig
    cfg = ModelConfig(vocab_size=tok.vocab_len(), d_model=64, n_heads=4, n_layers=2, d_ff=256, max_seq_len=32)
    m = FirebitoxLM(cfg)
    x = torch.tensor([[1, 2, 3, 4, 5]])
    logits, loss, _ = m(x, targets=x)
    assert logits.shape == (1, 5, tok.vocab_len())
    assert loss is not None
    print("forward ok", m.num_params())


def test_checkpoint_roundtrip():
    import tempfile
    d = tempfile.mkdtemp()
    tok = BPETokenizer(vocab_size=256)
    tok.train(["hello world " * 20], verbose=False)
    tok.save(os.path.join(d, "tok.json"))
    from core.model.transformer import ModelConfig
    cfg = ModelConfig(vocab_size=tok.vocab_len(), d_model=64, n_heads=4, n_layers=2, d_ff=256, max_seq_len=32)
    m = FirebitoxLM(cfg)
    m.save(os.path.join(d, "m.pt"), config=cfg)
    m2 = FirebitoxLM.load(os.path.join(d, "m.pt"))
    assert m2.num_params() == m.num_params()
    print("checkpoint ok")


if __name__ == "__main__":
    test_tokenizer_roundtrip()
    test_model_forward()
    test_checkpoint_roundtrip()
    print("ALL TESTS PASSED")
