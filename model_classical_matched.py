"""Classical CNN with a four-feature bottleneck, matched to HybridQNN."""
import torch
from torch import nn


class MatchedClassicalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.pre_quantum = nn.Linear(16 * 7 * 7, 4)
        self.classifier = nn.Linear(4, 9)

    def forward(self, images):
        x = self.features(images)
        x = torch.flatten(x, start_dim=1)
        x = torch.tanh(self.pre_quantum(x)) * torch.pi
        return self.classifier(x)

