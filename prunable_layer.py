"""
prunable_layer.py
=================
Part 1 – Custom PrunableLinear Layer

Each weight has a matching learnable gate_score.
  gate = sigmoid(gate_score)  →  value in (0, 1)
  pruned_weight = weight * gate
  output = input @ pruned_weight.T + bias

When a gate → 0, its weight is effectively removed (pruned).
Gradients flow through both weight and gate_scores automatically via autograd.
"""

import torch
import torch.nn as nn


class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that adds a learnable gate
    to every weight, enabling dynamic self-pruning during training.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Gate scores – same shape as weight.
        # Initialized to 0 so gates start at sigmoid(0) = 0.5 (neutral).
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming init for weights (good default for ReLU networks)
        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: gate_scores → gates ∈ (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: element-wise multiply – prunes weights whose gate ≈ 0
        pruned_weights = self.weight * gates

        # Step 3: linear transform (implemented from scratch, no nn.functional.linear)
        return x @ pruned_weights.t() + self.bias

    # ── Utility helpers ──────────────────────────────────────────────

    def get_gates(self) -> torch.Tensor:
        """Return current gate values detached from the computation graph."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of gates below threshold (treated as pruned)."""
        return (self.get_gates() < threshold).float().mean().item()
