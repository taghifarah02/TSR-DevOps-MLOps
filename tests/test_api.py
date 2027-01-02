
import os
import io

# Configure SQLite before importing the application database
os.environ["DATABASE_URL"] = "sqlite://"

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.database import Base, engine, SessionLocal
from app.main import app
from app.models import Prediction


# Create database tables for tests
Base.metadata.create_all(bind=engine)

client = TestClient(app)


def create_test_image():
    image = np.random.randint(
        0, 256, (100, 100, 3), dtype=np.uint8
    )

    success, encoded_image = cv2.imencode(".jpg", image)
    assert success

    return io.BytesIO(encoded_image.tobytes())


def fake_predict_image(image):
    return {
        "class_id": 14,
        "class_name": "Stop",
        "confidence": 98.5,
        "model_version": "1.0.0"
    }


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_model_card():
    response = client.get("/model-card")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "Traffic Sign Recognition CNN"
    assert data["model_version"] == "1.0.0"
    assert data["number_of_classes"] == 43
    assert data["input_shape"] == [32, 32, 1]
    assert data["output_shape"] == [43]


def test_predict_valid_image(monkeypatch):
    monkeypatch.setattr(
        "app.main.predict_image",
        fake_predict_image
    )

    image = create_test_image()

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image, "image/jpeg")}
    )

    assert response.status_code == 200

    prediction = response.json()["prediction"]

    assert prediction["class_id"] == 14
    assert prediction["class_name"] == "Stop"
    assert prediction["confidence"] == 98.5
    assert prediction["model_version"] == "1.0.0"


def test_predict_rejects_invalid_format():
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"hello", "text/plain")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Please upload a JPG or PNG image."


def test_predict_rejects_invalid_image():
    response = client.post(
        "/predict",
        files={"file": ("test.jpg", b"not an image", "image/jpeg")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file."


def test_predict_works_after_invalid_request(monkeypatch):
    monkeypatch.setattr(
        "app.main.predict_image",
        fake_predict_image
    )

    invalid_response = client.post(
        "/predict",
        files={"file": ("test.txt", b"hello", "text/plain")}
    )

    assert invalid_response.status_code == 400

    image = create_test_image()

    valid_response = client.post(
        "/predict",
        files={"file": ("test.jpg", image, "image/jpeg")}
    )

    assert valid_response.status_code == 200
    assert valid_response.json()["prediction"]["model_version"] == "1.0.0"


def test_predict_with_real_cnn():
    image = create_test_image()

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image, "image/jpeg")}
    )

    assert response.status_code == 200

    prediction = response.json()["prediction"]

    assert 0 <= prediction["class_id"] < 43
    assert isinstance(prediction["class_name"], str)
    assert 0 <= prediction["confidence"] <= 100
    assert prediction["model_version"] == "1.0.0"


def test_prediction_is_saved_in_database(monkeypatch):
    monkeypatch.setattr(
        "app.main.predict_image",
        fake_predict_image
    )

    image = create_test_image()

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image, "image/jpeg")}
    )

    assert response.status_code == 200

    db = SessionLocal()

    try:
        saved_prediction = (
            db.query(Prediction)
            .order_by(Prediction.id.desc())
            .first()
        )

        assert saved_prediction is not None
        assert saved_prediction.class_id == 14
        assert saved_prediction.class_name == "Stop"
        assert saved_prediction.confidence == 98.5
        assert saved_prediction.model_version == "1.0.0"

    finally:
        db.close()
