# LoRA Emotion Classifier

Type a sentence and the app tells you which of six emotions it expresses (sadness, joy, love, anger, fear, surprise), with a confidence bar for each. The model is **DistilBERT fine-tuned with LoRA**: instead of updating all of DistilBERT's weights, only small low-rank adapter matrices (plus the classification head) are trained, so the saved adapter is about 3 MB.

**Live demo:** [lora-emotion-classifier.vercel.app](https://lora-emotion-classifier.vercel.app) — an access code is required (available on request). The backend runs on Google Cloud Run and sleeps when idle, so the first request can be slow while the model loads.

## How it works

- **Model:** `distilbert-base-uncased` + LoRA adapter (rank 8, alpha 16, dropout 0.1) on the attention `q_lin` and `v_lin` layers, with a 6-way classification head.
- **Training:** 3 epochs, batch size 32, on a 14,400 / 1,600 train/eval split of 16,000 labelled sentences (matches the `dair-ai/emotion` training split).
- **Result:** **78.7% accuracy** on the 1,600-example eval split (epochs 1 to 3: 69.5%, 76.9%, 78.7%). Only 3 epochs on a small split, so this is a learning project, not a production model. Accuracy was measured on the held-out split only, not on a separate test set.
- **Backend:** FastAPI. `POST /predict` returns the top label and all six scores. `GET /health` lists the labels.
- **Frontend:** Next.js page with a text box and a bar per emotion.

## Run it locally

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env          # optional: set ACCESS_CODE
uvicorn main:app --reload --port 8000
```
```bash
cd frontend
npm install
npm run dev                   # http://localhost:3000
```

To retrain: `python train.py` (downloads the dataset, writes `trained_model/`). `train.py` was rebuilt from the saved run's settings, so a retrain may differ slightly.

## Configuration (backend)

| Variable | Purpose |
|---|---|
| `ACCESS_CODE` | If set, requests need an `X-Access-Code` header |
| `ALLOWED_ORIGINS` | Comma-separated website addresses allowed to call the API |
| `MAX_TEXT_CHARS` | Longest accepted text (default 2000; the model reads the first 128 tokens) |

Frontend: `NEXT_PUBLIC_API_URL` (backend address, no trailing slash).

## Known limits

- Six fixed emotions; text outside that vocabulary is forced into the nearest one.
- Short single-sentence inputs work best; only the first 128 tokens are read.
- No rate limiting beyond the access code.
