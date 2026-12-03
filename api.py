import os
import sys
from contextlib import asynccontextmanager

cwd = os.getcwd()
sys.path = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(cwd)]

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

MODEL_DIR = "./saved_emotion_model"
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["classifier"] = pipeline(
        "text-classification", model=MODEL_DIR, tokenizer=MODEL_DIR
    )
    yield
    ml_models.clear()

app = FastAPI(title="Customer Feedback Emotion Classifier API", lifespan=lifespan)

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    label: str
    confidence: float

@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=422, detail="Input text must not be empty.")

    res = ml_models["classifier"](payload.text.strip())[0]
    return PredictResponse(label=res["label"], confidence=round(float(res["score"]), 4))