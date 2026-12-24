"""
Member 4 — CNN Architecture
Defines the FootballSceneCNN model (Conv2d -> ReLU -> MaxPool2d -> Flatten -> Linear)
matching the course section CNN architecture.
"""

import torch
import torch.nn as nn


class FootballSceneCNN(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 128 -> 64
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 64 -> 32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32 -> 16
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


if __name__ == "__main__":
    model = FootballSceneCNN(num_classes=3)
    dummy = torch.randn(4, 3, 128, 128)
    out = model(dummy)
    print(model)
    print("Dummy input:", tuple(dummy.shape), "-> output:", tuple(out.shape))
