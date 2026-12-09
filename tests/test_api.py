
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api.main as api_main


# --------------------------------------------------
# Fake model for API testing
# --------------------------------------------------

class FakeHybridEmotionSystem:

    def predict(self, image, filename, consent_confirmed):

        if not consent_confirmed:
            return {
                "success": False,
                "status": "blocked",
                "message": "Consent is required.",
                "predicted_class": None,
                "confidence": None,
                "margin": None,
                "review_required": True,
                "probabilities": None,
                "fired_rules": ["H02"],
                "disclaimer": "This system classifies visible facial expressions only."
            }

        return {
            "success": True,
            "status": "success",
            "message": "Prediction completed.",
            "predicted_class": "Happy",
            "confidence": 0.85,
            "margin": 0.60,
            "review_required": False,
            "probabilities": {
                "Angry": 0.02,
                "Disgust": 0.01,
                "Fear": 0.02,
                "Happy": 0.85,
                "Sad": 0.04,
                "Surprise": 0.03,
                "Neutral": 0.03
            },
            "fired_rules": [],
            "disclaimer": "This system classifies visible facial expressions only."
        }


# --------------------------------------------------
# Test fixture
# --------------------------------------------------

@pytest.fixture
def client(monkeypatch):

    monkeypatch.setattr(
        api_main,
        "HybridEmotionSystem",
        FakeHybridEmotionSystem
    )

    with TestClient(api_main.app) as test_client:
        yield test_client


# --------------------------------------------------
# Helper: create test image
# --------------------------------------------------

def create_test_image():

    image = Image.new("RGB", (48, 48), color="gray")

    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")
    image_bytes.seek(0)

    return image_bytes


# --------------------------------------------------
# HEALTH TESTS
# --------------------------------------------------

def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


# --------------------------------------------------
# PREDICTION TESTS
# --------------------------------------------------

def test_predict_valid_image(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "test.png",
                create_test_image(),
                "image/png"
            )
        },
        data={"consent_confirmed": "true"}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["success"] is True
    assert result["predicted_class"] == "Happy"
    assert result["confidence"] == 0.85


def test_predict_without_consent(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "test.png",
                create_test_image(),
                "image/png"
            )
        },
        data={"consent_confirmed": "false"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "blocked"


def test_predict_without_file(client):

    response = client.post(
        "/predict",
        data={"consent_confirmed": "true"}
    )

    assert response.status_code == 422


def test_predict_without_consent_field(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "test.png",
                create_test_image(),
                "image/png"
            )
        }
    )

    assert response.status_code == 422


def test_predict_invalid_image(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "invalid.png",
                b"this is not an image",
                "image/png"
            )
        },
        data={"consent_confirmed": "true"}
    )

    assert response.status_code == 400
    assert "not a valid image" in response.json()["detail"]


def test_predict_empty_file(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "empty.png",
                b"",
                "image/png"
            )
        },
        data={"consent_confirmed": "true"}
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


# --------------------------------------------------
# EXPLANATION TESTS
# --------------------------------------------------

def test_explain_valid_image(client):

    response = client.post(
        "/explain",
        files={
            "file": (
                "test.png",
                create_test_image(),
                "image/png"
            )
        },
        data={"consent_confirmed": "true"}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["success"] is True
    assert result["predicted_class"] == "Happy"
    assert isinstance(result["explanation"], list)


def test_explain_without_file(client):

    response = client.post(
        "/explain",
        data={"consent_confirmed": "true"}
    )

    assert response.status_code == 422


def test_explain_invalid_image(client):

    response = client.post(
        "/explain",
        files={
            "file": (
                "invalid.png",
                b"invalid image content",
                "image/png"
            )
        },
        data={"consent_confirmed": "true"}
    )

    assert response.status_code == 400
