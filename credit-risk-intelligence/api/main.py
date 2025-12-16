from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.explain_shap import build_explainer, explain_instance, load_artifacts
from src.strategy import recommend_strategy


class TopFactor(BaseModel):
    feature: str
    shap_value: float


class ScoreRequest(BaseModel):
    features: Dict[str, float] = Field(..., description="Borrower feature values")


class ScoreResponse(BaseModel):
    score: float
    risk_bucket: str
    top_factors: List[TopFactor]
    strategy: Dict[str, str]
    model_info: Dict[str, Optional[str]]


def load_model_and_explainer():
    model, background, feature_names = load_artifacts()
    explainer = build_explainer(model, background)
    return model, explainer, feature_names


app = FastAPI(title="Credit Risk API", version="0.1.0")
model, explainer, feature_names = load_model_and_explainer()
metrics_path = Path("artifacts/metrics.json")
metrics_info = metrics_path.read_text() if metrics_path.exists() else None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest):
    payload = request.features
    missing = [f for f in feature_names if f not in payload]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")
    row = pd.DataFrame([payload], columns=feature_names)
    try:
        proba = model.predict_proba(row)[0, 1]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}") from exc
    top = explain_instance(model, explainer, feature_names, payload, top_k=5)
    strat = recommend_strategy(proba, top)
    response = ScoreResponse(
        score=float(proba),
        risk_bucket=strat["risk_bucket"],
        top_factors=top,
        strategy=strat,
        model_info={"metrics": metrics_info, "artifact": "artifacts/model.joblib"},
    )
    return response

