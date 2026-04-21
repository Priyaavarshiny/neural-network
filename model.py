"""
model.py
========
Part 1 (continued) – Neural Network Definition

A simple 4-layer feed-forward network for CIFAR-10 (10 classes).
All linear layers are PrunableLinear so every weight has a learnable gate.

Architecture:
  Input (3072) → FC1(512) → BN → ReLU → Dropout
              → FC2(256)  → BN → ReLU → Dropout
              → FC3(128)  → BN → ReLU
              → FC4(10)   → Logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from prunable_layer import PrunableLinear


class SelfPruningNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()

        # All linear layers use PrunableLinear
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        self.fc4 = PrunableLinear(128, 10)

        # Batch norm for stable training
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)                          # (B, 3072)
        x = F.relu(self.bn1(self.fc1(x)))            # (B, 512)
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))            # (B, 256)
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))            # (B, 128)
        x = self.fc4(x)                              # (B, 10) logits
        return x

    def prunable_layers(self):
        """Yield every PrunableLinear layer in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module
