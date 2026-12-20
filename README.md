# Firebitox

Open-source AI ecosystem with a model trained from scratch. Zero cost.

## Status
- Tokenizer BPE (from scratch)
- Transformer model (from scratch) ~1.3M params
- Training engine
- Inference engine
- Checkpoint save/load
- FastAPI backend
- Web chat UI
- Persian & English

## Setup

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy fastapi uvicorn pydantic
python scripts/train.py --epochs 8
cd apps/backend && python -m uvicorn main:app --port 8000

## Limitations
- No GPU: small model, CPU training.
- Limited training data: low response quality.
- Agent/Skills/Coding/Creative in progress.
- Free services not permanent.

## License
MIT
