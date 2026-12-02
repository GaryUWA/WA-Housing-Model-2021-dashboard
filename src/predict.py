import json
import os
from pathlib import Path

import joblib
import pandas as pd
import requests

# Model files downloaded by src/download_model.py
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Service address; when it isn't set, the dashboard uses its own copy of the model
API_URL = os.getenv("API_URL")


def load_model():
    """Load the trained model and its feature info."""
    model = joblib.load(MODELS_DIR / "rent_model.joblib")
    with open(MODELS_DIR / "model_info.json", encoding="utf-8") as f:
        model_info = json.load(f)
    return model, model_info


def prepare_input(features, model_info):
    """Return the 16 features in model order, clipped to the model's valid ranges."""
    ranges = model_info["feature_ranges"]

    # Clip because the stored ranges are rounded to 4 decimal places
    return {
        name: min(max(float(features[name]), ranges[name]["min"]), ranges[name]["max"])
        for name in model_info["features"]
    }


def predict_local(features, model, model_info):
    """Predict median weekly rent with the dashboard's own model."""
    input_df = pd.DataFrame([prepare_input(features, model_info)])
    return round(float(model.predict(input_df)[0]))


def predict_service(features, model_info, api_url):
    """Predict median weekly rent with the service."""
    response = requests.post(f"{api_url}/predict", json=prepare_input(features, model_info), timeout=10)
    response.raise_for_status()
    return response.json()["predicted_rent"]
