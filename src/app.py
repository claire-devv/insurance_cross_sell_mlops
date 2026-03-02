"""
FastAPI application for serving the insurance cross‑sell model.

The service loads the trained model and preprocessor at startup and exposes
two endpoints:

* `/health` (GET): Returns a simple JSON response indicating that the
  service is alive.
* `/predict` (POST): Accepts a JSON object representing a customer's
  features and returns the predicted probability of purchasing an
  additional policy.

Model and preprocessor paths can be set via environment variables:

    MODEL_PATH: path to the trained model (.pkl)
    PREPROCESSOR_PATH: path to the fitted preprocessor (.pkl)

If not provided, the default paths in the `models/` directory are used.
"""

import os
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from utils import load_artifacts

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")
PREPROCESSOR_PATH = os.getenv("PREPROCESSOR_PATH", "models/preprocessor.pkl")

try:
    model, preprocessor = load_artifacts(MODEL_PATH, PREPROCESSOR_PATH)
except Exception as exc:
    raise RuntimeError(f"Failed to load model or preprocessor: {exc}")

app = FastAPI(title="Insurance Cross‑Sell API")


class CustomerFeatures(BaseModel):
    """Schema describing the input features for prediction."""
    # Define example fields; adjust these to match your dataset
    age: float
    annual_income: float
    gender: str
    vehicle_ownership: int
    previous_policies: int

    # You can include other fields from your dataset here. When adding
    # categorical fields, ensure their values match those seen during
    # training or update the preprocessor accordingly.


@app.get("/health")
def health() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/predict")
def predict(features: CustomerFeatures) -> dict:
    """Predict the probability of cross‑selling based on customer features."""
    try:
        # Convert input to DataFrame with a single row
        input_df = pd.DataFrame([features.dict()])
        # Apply preprocessing
        processed = preprocessor.transform(input_df)
        # Predict probability of class 1 (purchase additional policy)
        prob = model.predict_proba(processed)[0][1]
        return {"cross_sell_probability": float(prob)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))