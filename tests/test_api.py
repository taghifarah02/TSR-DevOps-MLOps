
import io

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def create_test_image():
    image = np.random.randint(
        0, 256, (100, 100, 3), dtype=np.uint8
    )

    success, encoded_image = cv2.imencode(".jpg", image)

    assert success

    return io.BytesIO(encoded_image.tobytes())


def test_predict_valid_image(monkeypatch):
    def fake_predict_image(image):
        return {
            "class_id": 14,
            "class_name": "Stop",
            "confidence": 98.5
        }

    monkeypatch.setattr("app.main.predict_image", fake_predict_image)

    image = create_test_image()

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image, "image/jpeg")}
    )

    assert response.status_code == 200
    assert response.json()["prediction"]["class_id"] == 14
    assert response.json()["prediction"]["confidence"] == 98.5


def test_predict_rejects_invalid_format():
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"hello", "text/plain")}
    )

    assert response.status_code == 400


def test_predict_rejects_invalid_image():
    response = client.post(
        "/predict",
        files={"file": ("test.jpg", b"not an image", "image/jpeg")}
    )

    assert response.status_code == 400
