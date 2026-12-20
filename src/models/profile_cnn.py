"""Small 1-D profile CNN used by the B3 comparison pipeline."""
from __future__ import annotations
import torch
from torch import nn

class ProfileCNN(nn.Module):
    def __init__(self, num_classes: int = 19, input_length: int = 128) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_length = input_length
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * max(1, input_length // 8), num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3:
            raise ValueError("ProfileCNN expects (batch, length) or (batch, channels, length)")
        if x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)
        return self.classifier(self.features(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def Small(cls, num_classes: int = 19) -> "ProfileCNN":
        return cls(num_classes=num_classes, input_length=128)
