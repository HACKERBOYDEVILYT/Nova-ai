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
- FastAPI inference API and Bengali web chat interface

## Repository layout

```text
.
├── tokenizer.py
├── transformer.py
├── train.py
├── evaluate.py
├── generate.py
├── web_api.py             # FastAPI inference server
├── web/
│   └── index.html         # Bengali chat UI
├── render.yaml            # Render deployment blueprint
├── requirements.txt
├── dataset/
│   └── raw/               # Add your own UTF-8 training documents
├── checkpoints/           # generated locally; not committed
└── nova_vocab.json        # generated locally; not committed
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
# .venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Prepare and train your model

Put UTF-8 `.txt` source documents under `dataset/raw/`. Use text that you own, have permission to use, or that is appropriately licensed.

```bash
python prepare_data.py
python build_tokenizer.py
python train.py
```

The repository currently includes only a tiny demonstration training file. It is not sufficient to produce useful conversational ability. Add a substantial, clean, appropriately licensed corpus before expecting meaningful results.

After training, the web server needs both:
- `checkpoints/best.pt`
- `nova_vocab.json`

These are model artifacts and are intentionally excluded from Git. Do not commit private datasets or sensitive information.

## Run the website locally

With the trained model artifacts in place:

```bash
uvicorn web_api:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser. API endpoints:
- `GET /api/health` — reports whether the model artifacts are present
- `POST /api/chat` — generates a reply
- `GET /docs` — interactive API documentation

Example request:

```bash
curl -X POST http://localhost:8000/api/chat \\
  -H "Content-Type: application/json" \\
  -d '{"message":"হ্যালো NOVA","max_new_tokens":80,"temperature":0.8,"top_k":40}'
```

Optional environment variables:
- `NOVA_CHECKPOINT`: checkpoint path (default `checkpoints/best.pt`)
- `NOVA_TOKENIZER`: tokenizer JSON path (default `nova_vocab.json`)
- `NOVA_MAX_PROMPT_CHARS`: input limit (default 1200)
- `NOVA_ALLOWED_ORIGINS`: comma-separated browser origins if the UI is hosted separately

If the checkpoint or tokenizer is absent, the website still loads and shows that the model is awaiting training; chat requests return HTTP 503. It does not silently serve random untrained weights.

## Host the frontend on GitHub Pages

The static Bengali chat interface can be hosted free with GitHub Pages. A GitHub Actions workflow is included at `.github/workflows/pages.yml`; it publishes the contents of `web/` whenever that folder changes on `main`.

1. Open the repository **Settings → Pages**.
2. Under **Build and deployment**, set **Source** to **GitHub Actions**.
3. Open **Actions → Deploy NOVA ZERO frontend to GitHub Pages** and check the deployment run.
4. After a successful run, the website URL is shown in the workflow's deployment environment. It normally has the form `https://HACKERBOYDEVILYT.github.io/Nova-ai/`.

GitHub Pages hosts only the static frontend. It cannot run the Python/FastAPI server or PyTorch model. Until a separate backend is deployed, the page will display a server-connection message when you try to chat.

When a backend is available, set its base URL in `web/index.html` by defining `window.NOVA_API_BASE = "https://YOUR-BACKEND-DOMAIN"` before the main chat script. The backend must allow the GitHub Pages origin through CORS. Do not put API secrets in this public frontend.

## Deploy to Render

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint** and select this repository. Render reads `render.yaml`.
3. Make the trained artifacts available at the paths configured by `NOVA_CHECKPOINT` and `NOVA_TOKENIZER`. For production, use private object storage or a persistent disk supported by your hosting plan; do not expose private training data.
4. Deploy, then open the service URL.

The included Render blueprint is a deployment starting point. Hosting plans, memory limits, build limits, and persistent-disk availability vary. A successful deployment of the web service does not mean a trained model is available; verify `/api/health` before using chat.

## Evaluate and generate

```bash
python evaluate.py --dataset dataset/validation.txt
python generate.py --prompt "আমি"
python chat.py
python smoke_test.py
```

Keep the tokenizer vocabulary fixed after training starts; changing it makes existing checkpoints incompatible.

## Important limitations

- This project trains from random initialization; it does not contain pretrained model weights.
- The tokenizer is character-level and the default model is deliberately small. Quality will be limited, especially with a tiny dataset.
- Training is not practical on a 4 GB iPhone. Use a suitable cloud/desktop PyTorch environment, then investigate a separate mobile inference port.
- `memory.py` stores chat history; it does not teach new knowledge to the model or update its weights.
- `safety.py` is a basic configurable filter, not a complete security boundary.
- The web API currently has no user accounts or persistent per-user chat history. Put authentication, rate limiting, and monitoring in front of a public production deployment.
- Do not commit private datasets, personal chat logs, API keys, passwords, checkpoints, or other sensitive files.

## License

No license has been added yet. All rights remain with the respective authors until a license is explicitly selected.
