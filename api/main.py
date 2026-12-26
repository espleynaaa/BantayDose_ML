import os
import joblib
import pandas as pd

from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from pathlib import Path


API_KEY = os.getenv("BANTAYDOSE_API_KEY")

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)

async def verify_api_key(api_key: str = Depends(api_key_header)):
    if not API_KEY or api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "bantaydose_model.pkl"
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
features = artifact["features"]

app = FastAPI(title="BantayDose ML API")

class PredictionInput(BaseModel):
    scheduled_hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    is_claimed: bool
    caregiver_completion_rate: float = Field(ge=0, le=1)
    caregiver_unconfirmed_count: int = Field(ge=0)
    caregiver_avg_delay: float = Field(ge=0)

@app.get('/')
def root():
    return {'message': 'BantayDose API is running'}

@app.post('/predict')
def predict(data: PredictionInput, _: None = Depends(verify_api_key)):
    input_df = pd.DataFrame([data.model_dump()])
    input_df = input_df[features]

    prediction = int(model.predict(input_df)[0])

    class_1_index = list(model.classes_).index(1)

    probability = float(
        model.predict_proba(input_df)[0][class_1_index]
    )

    return {
        'prediction': prediction,
        'label': 'potentially_unconfirmed' if prediction == 1 else 'not_flagged',
        'unconfirmed_probability': round(probability, 4),
        'notice': 'ML prediction only. Actual dose status depends on caregiver confirmation.'
    }