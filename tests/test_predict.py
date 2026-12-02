import json
from pathlib import Path

import pytest

from src import predict
from src.predict import load_model, predict_local, predict_service, prepare_input

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "suburbs_2021.geojson"


def load_suburb(name):
    """Return one suburb's values from the map data."""
    with open(DATA_PATH, encoding="utf-8") as f:
        features = json.load(f)["features"]
    return next(feature["properties"] for feature in features if feature["properties"]["suburb_name"] == name)


@pytest.fixture(scope="module")
def model_and_info():
    """Load the model once for all tests (needs models/ downloaded)."""
    return load_model()


def test_local_prediction(model_and_info):
    """Collingwood Heights (actual $323/week) is predicted at $321, as in the service."""
    model, model_info = model_and_info
    assert predict_local(load_suburb("Collingwood Heights"), model, model_info) == 321


def test_prepare_input_order_and_clipping(model_and_info):
    """Inputs have the 16 features in model order and are clipped to the valid ranges."""
    _, model_info = model_and_info
    inputs = prepare_input(load_suburb("Innaloo"), model_info)

    assert list(inputs) == model_info["features"]
    # Innaloo's share of semi-detached dwellings (0.61564) is just above the rounded maximum
    assert inputs["pct_semi"] == model_info["feature_ranges"]["pct_semi"]["max"]


def test_service_request(model_and_info, monkeypatch):
    """The service is sent exactly the 16 features, and its prediction is returned."""
    _, model_info = model_and_info
    sent = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"predicted_rent": 321}

    def fake_post(url, json, timeout):
        sent["url"], sent["json"] = url, json
        return FakeResponse()

    # Replace the real request so the test doesn't need the service running
    monkeypatch.setattr(predict.requests, "post", fake_post)
    result = predict_service(load_suburb("Collingwood Heights"), model_info, "http://localhost:5000")

    assert result == 321
    assert sent["url"] == "http://localhost:5000/predict"
    assert list(sent["json"]) == model_info["features"]
