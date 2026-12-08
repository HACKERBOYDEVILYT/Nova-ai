# NOVA ZERO

A small decoder-only Transformer language-model project built from randomly initialized weights with a custom character-level tokenizer. It is an educational research project, not a pretrained assistant or a production-ready LLM.

## Current features

- Custom character tokenizer with Bangla and English text support
- Decoder-only causal Transformer implemented in PyTorch
- Dataset preparation and vocabulary-building scripts
- Training with checkpoints and resume support
- Loss/perplexity evaluation
- Text generation and terminal chat interface
- JSON conversation memory
- Configurable input/output filtering

## Repository layout

```text
.
├── tokenizer.py
├── build_tokenizer.py
├── transformer.py
├── prepare_data.py
├── train.py
├── evaluate.py
├── inference.py
├── chat.py
├── generate.py
├── memory.py
├── safety.py
├── config.py
├── dataset/
│   └── training.txt
├── checkpoints/          # generated locally; not committed
├── nova_vocab.json       # generated locally
└── nova_memory.json      # generated locally
```

## Requirements

- Python 3.10+
- PyTorch 2.2+
- A computer or cloud notebook for training

Install dependencies:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Prepare your own dataset

Put UTF-8 `.txt` source documents under `dataset/raw/`. Use text that you own, have permission to use, or that is appropriately licensed.

```bash
python prepare_data.py
python build_tokenizer.py
python train.py
```

The repository currently includes only a tiny demonstration training file. It is not sufficient to produce useful conversational ability. Add a substantial, clean, appropriately licensed corpus before expecting meaningful results.

## Evaluate and generate

After training has produced `checkpoints/best.pt`:

```bash
python evaluate.py --dataset dataset/validation.txt
python generate.py --prompt "আমি"
python chat.py
```

The validation and test files are created by `prepare_data.py` when enough separate source documents exist. Keep the tokenizer vocabulary fixed after training starts; changing it makes existing checkpoints incompatible.

## Important limitations

- This project trains from random initialization; it does not contain pretrained model weights.
- The tokenizer is character-level and the default model is deliberately small. Quality will be limited, especially with a tiny dataset.
- Training is not practical on a 4 GB iPhone. Use a suitable cloud/desktop PyTorch environment, then investigate a separate mobile inference port.
- `memory.py` stores chat history; it does not teach new knowledge to the model or update its weights.
- `safety.py` is a basic configurable filter, not a complete security boundary. Do not treat regex checks as reliable prompt-injection protection.
- Do not commit private datasets, personal chat logs, API keys, passwords, checkpoints, or other sensitive files.

## License

No license has been added yet. All rights remain with the respective authors until a license is explicitly selected.
