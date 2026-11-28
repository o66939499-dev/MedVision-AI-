
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from pathlib import Path

from model import MedVisionCNN


# Anatomical class labels
CLASS_NAMES = [
    "Heart",
    "Lungs",
    "Liver",
    "Brain",
    "Kidneys"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model(model_path="medvision_cnn.pth"):
    """Load the trained MedVision AI model."""

    model = MedVisionCNN(num_classes=5).to(DEVICE)

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            "Train the model first."
        )

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def preprocess_image(image_path):
    """Prepare an image for CNN classification."""

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    return image_tensor.to(DEVICE)


def predict_image(image_path, model_path="medvision_cnn.pth"):
    """Predict the anatomical image category."""

    model = load_model(model_path)
    image_tensor = preprocess_image(image_path)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

    confidence, predicted_class = torch.max(
        probabilities, dim=1
    )

    result = {
        "prediction": CLASS_NAMES[predicted_class.item()],
        "confidence": round(confidence.item() * 100, 2)
    }

    return result


if __name__ == "__main__":

    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    try:
        result = predict_image(sys.argv[1])

        print("\nMedVision AI Prediction")
        print("-----------------------")
        print("Category:", result["prediction"])
        print("Confidence:", str(result["confidence"]) + "%")

    except Exception as error:
        print("Error:", error)
      
