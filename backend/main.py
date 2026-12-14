import hmac
import json
import os

import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from peft import PeftConfig, PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

load_dotenv()

ACCESS_CODE = os.getenv("ACCESS_CODE", "")  # empty means no code is asked for
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "2000"))
MODEL_DIR = os.getenv("MODEL_DIR", "trained_model")

app = FastAPI(title="LoRA Emotion Classifier")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Access-Code"],
)

model = None
tokenizer = None
labels = []


def load_model():
    global model, tokenizer, labels
    with open(f"{MODEL_DIR}/label_mapping.json") as f:
        labels = json.load(f)
    config = PeftConfig.from_pretrained(MODEL_DIR)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model_name_or_path, num_labels=len(labels)
    )
    model = PeftModel.from_pretrained(base_model, MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path)
    model.eval()


load_model()


def check_access(x_access_code: str = Header(default="")):
    if ACCESS_CODE and not hmac.compare_digest(x_access_code.encode(), ACCESS_CODE.encode()):
        raise HTTPException(status_code=401, detail="Access code required")


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


@app.get("/")
def root():
    return {"status": "LoRA emotion classifier running"}


@app.get("/health")
def health():
    return {"status": "ok", "labels": labels, "base_model": "distilbert-base-uncased"}


@app.post("/predict", dependencies=[Depends(check_access)])
def predict(req: TextRequest):
    inputs = tokenizer(req.text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = F.softmax(outputs.logits, dim=1)[0].tolist()
    scores = {labels[i]: round(probs[i], 4) for i in range(len(labels))}
    top_label = labels[max(range(len(probs)), key=probs.__getitem__)]
    return {"label": top_label, "scores": scores, "text": req.text}
