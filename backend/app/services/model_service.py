
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

WASTE_INSTRUCTIONS = {
    "cardboard": "Placez le carton dans le bac de recyclage adapté.",
    "glass": "Déposez le verre dans un conteneur de collecte du verre.",
    "metal": "Placez le métal dans le bac de recyclage adapté.",
    "paper": "Placez le papier dans le bac de recyclage adapté.",
    "plastic": "Triez le plastique selon les consignes locales.",
    "trash": "Placez ce déchet dans le bac des déchets non recyclables."
}

class WasteClassifier:


    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        BASE_DIR = Path(__file__).resolve().parents[3]
        MODEL_PATH = BASE_DIR / "ml" / "models" / "best_mobilenetv3.pth"

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=False
        )

        self.classes = checkpoint["classes"]
        self.img_size = checkpoint["img_size"]

        self.model = models.mobilenet_v3_small(weights=None)

        num_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(
            num_features,
            len(self.classes)
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, image: Image.Image):

        image = image.convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted_idx = torch.max(
                probabilities, dim=1
            )

        predicted_class = self.classes[predicted_idx.item()]

        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence.item(), 4),
            "instruction": WASTE_INSTRUCTIONS[predicted_class]
        }

classifier = WasteClassifier()
