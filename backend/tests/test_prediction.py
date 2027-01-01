
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app

client = TestClient(app)


def create_valid_image():
    buffer = BytesIO()
    image = Image.new("RGB", (224, 224), color="white")
    image.save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer


def test_valid_image():
    image = create_valid_image()

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image, "image/jpeg")}
    )

    assert response.status_code == 200
    assert "predicted_class" in response.json()
    assert "confidence" in response.json()


def test_empty_file():
    response = client.post(
        "/predict",
        files={"file": ("empty.jpg", BytesIO(b""), "image/jpeg")}
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_unsupported_format():
    buffer = BytesIO()
    image = Image.new("RGB", (224, 224), color="white")
    image.save(buffer, format="BMP")
    buffer.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test.bmp", buffer, "image/bmp")}
    )

    assert response.status_code == 400
    assert "unsupported" in response.json()["detail"].lower()

def test_corrupted_image():
    response = client.post(
        "/predict",
        files={"file": ("corrupted.jpg", BytesIO(b"not an image"), "image/jpeg")}
    )

    assert response.status_code == 400
    assert "corrupted" in response.json()["detail"].lower()


def test_oversized_image():
    oversized_content = b"x" * (5 * 1024 * 1024 + 1)

    response = client.post(
        "/predict",
        files={"file": ("large.jpg", BytesIO(oversized_content), "image/jpeg")}
    )

    assert response.status_code == 413

def test_missing_file():
    response = client.post("/predict")

    assert response.status_code == 422


def test_model_unavailable(monkeypatch):
    def mock_predict(image):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(
        "backend.app.routes.prediction.classifier.predict",
        mock_predict
    )

    image = create_valid_image()

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image, "image/jpeg")}
    )

    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"].lower()