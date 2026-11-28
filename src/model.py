
import torch
import torch.nn as nn


class MedVisionCNN(nn.Module):
    """
    CNN model for educational human anatomy image classification.

    Input: RGB images of size 224x224
    Output: 5 anatomical classes
    """

    def __init__(self, num_classes=5):
        super(MedVisionCNN, self).__init__()

        self.features = nn.Sequential(
            # Convolutional block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolutional block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolutional block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolutional block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    model = MedVisionCNN(num_classes=5)

    sample_input = torch.randn(2, 3, 224, 224)
    output = model(sample_input)

    print("MedVision AI CNN initialized successfully!")
    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)
    print("Number of parameters:",
          sum(p.numel() for p in model.parameters()))
  
