from PIL import Image
from backend.app.services.model_service import WasteClassifier


def test_model_loading():
    classifier = WasteClassifier()
    assert classifier.model is not None
    assert len(classifier.classes) == 6


def test_prediction():
    classifier = WasteClassifier()

    image = Image.new("RGB", (224, 224), color="white")
    result = classifier.predict(image)

    assert "predicted_class" in result
    assert "confidence" in result
    assert "instruction" in result

    assert result["predicted_class"] in classifier.classes
    assert 0 <= result["confidence"] <= 1