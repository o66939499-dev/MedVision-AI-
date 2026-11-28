
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from PIL import Image
from pathlib import Path


# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset"
MODEL_PATH = ROOT / "medvision_cnn.pth"

# Training configuration
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001
IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Image preprocessing
image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


class AnatomyDataset(Dataset):

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        image = image_transform(image)

        return image, label


def prepare_data():

    dataset = datasets.ImageFolder(
        root=str(DATASET_PATH)
    )

    class_names = dataset.classes
    targets = dataset.targets

    print("Detected classes:", class_names)
    print("Total images:", len(dataset))

    if len(class_names) != 5:
        raise ValueError(
            "Expected exactly 5 organ folders."
        )

    class_counts = {
        name: targets.count(index)
        for index, name in enumerate(class_names)
    }

    print("Class distribution:", class_counts)

    if min(class_counts.values()) < 7:
        raise ValueError(
            "Please add at least 7 images per class "
            "before training. More images are recommended."
        )

    indices = list(range(len(dataset)))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=0.15,
        random_state=42,
        stratify=targets
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.1765,
        random_state=42,
        stratify=[targets[i] for i in train_val_idx]
    )

    samples = dataset.samples

    train_data = AnatomyDataset(
        [samples[i] for i in train_idx]
    )

    val_data = AnatomyDataset(
        [samples[i] for i in val_idx]
    )

    test_data = AnatomyDataset(
        [samples[i] for i in test_idx]
    )

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader, class_names


def evaluate(model, loader):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(labels.tolist())

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return accuracy, all_labels, all_predictions


def train():

    from model import MedVisionCNN

    train_loader, val_loader, test_loader, class_names = (
        prepare_data()
    )

    model = MedVisionCNN(
        num_classes=len(class_names)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_accuracy = 0.0

    print("\nStarting MedVision AI training...")
    print("Device:", DEVICE)

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        val_accuracy, _, _ = evaluate(
            model,
            val_loader
        )

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f} "
            f"Validation Accuracy: {val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("Best model saved.")

    # Final evaluation on the independent test set
    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    test_accuracy, labels, predictions = evaluate(
        model,
        test_loader
    )

    print("\nFinal Test Accuracy:", round(test_accuracy, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            labels,
            predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )

    print("\nTraining completed.")


if __name__ == "__main__":
    train()

