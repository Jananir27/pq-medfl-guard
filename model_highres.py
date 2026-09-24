"""Compact CNN for PathMNIST-224.

Adaptive global pooling prevents the classifier parameter count from exploding
with 224x224 inputs, which is important for later CKKS model-update encryption.
"""

import torch.nn as nn

from config import NUM_CLASSES


class HighResMedicalCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Linear(128, NUM_CLASSES)

    def forward(self, images):
        features = self.features(images)
        features = features.flatten(1)
        return self.classifier(features)
