from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np


# Create FastAPI application
app = FastAPI(
    title="Breast Cancer Prediction API",
    description="ML API for breast cancer classification",
    version="1.0"
)


# Load trained model
model = joblib.load("models/breast_cancer_model.pkl")


# Request structure
class PredictionRequest(BaseModel):
    features: list[float]


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Breast Cancer Prediction API is running"
    }


# Prediction endpoint
@app.post("/predict")
def predict(request: PredictionRequest):

    # Convert input to numpy array
    features = np.array(request.features).reshape(1, -1)

    # Make prediction
    prediction = model.predict(features)[0]

    return {
        "prediction": int(prediction)
    }