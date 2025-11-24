from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
from pathlib import Path
from typing import List
import numpy as np

app = FastAPI(title="YouTube Sentiment Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = Path("models")
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODEL_DIR / "sentiment_model.joblib"

vectorizer = None
model = None

@app.on_event("startup")
async def load_models():
    global vectorizer, model
    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    print("Models loaded successfully")

@app.get("/")
async def root():
    return {"message": "YouTube Sentiment Analysis API", "status": "running"}

@app.get("/health")
async def health():
    if vectorizer is None or model is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return {
        "status": "healthy",
        "model": "Logistic Regression",
        "vectorizer": "TF-IDF"
    }

@app.post("/predict_batch")
async def predict_batch(data: dict):
    try:
        comments = data.get("comments", [])
        
        if not comments:
            raise HTTPException(status_code=400, detail="No comments provided")
        
        if vectorizer is None or model is None:
            raise HTTPException(status_code=503, detail="Models not loaded")
        
        comments_tfidf = vectorizer.transform(comments)
        predictions = model.predict(comments_tfidf)
        probabilities = model.predict_proba(comments_tfidf)
        
        sentiment_map = {-1: "negative", 0: "neutral", 1: "positive"}
        
        results = []
        for i, comment in enumerate(comments):
            results.append({
                "text": comment,
                "sentiment": sentiment_map[predictions[i]],
                "label": int(predictions[i]),
                "confidence": float(np.max(probabilities[i]) * 100)
            })
        
        label_counts = {-1: 0, 0: 0, 1: 0}
        for pred in predictions:
            label_counts[pred] += 1
        
        total = len(predictions)
        statistics = {
            "total": total,
            "negative": label_counts[-1],
            "neutral": label_counts[0],
            "positive": label_counts[1],
            "negative_percent": round(label_counts[-1] / total * 100, 2),
            "neutral_percent": round(label_counts[0] / total * 100, 2),
            "positive_percent": round(label_counts[1] / total * 100, 2)
        }
        
        return {
            "results": results,
            "statistics": statistics
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))