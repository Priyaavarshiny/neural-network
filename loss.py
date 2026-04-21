"""
loss.py
=======
Part 2 – Sparsity Regularization Loss

Total Loss = CrossEntropyLoss + λ × SparsityLoss

SparsityLoss = L1 norm of all gate values across every PrunableLinear layer
             = Σ gate_i   (gates are always positive after sigmoid)

WHY L1 ENCOURAGES SPARSITY:
  • L1 gradient = ±1 (constant), regardless of the gate's magnitude.
  • Even a tiny gate (e.g. 0.001) receives the same push toward zero as a
    large gate (e.g. 0.9).
  • This constant pressure drives values to EXACTLY zero, not just near zero.
  • L2 (Σ gate²) shrinks values but the gradient 2x → 0 as x → 0,
    so weights stall near zero rather than reaching it.
"""

import torch
from model import SelfPruningNet


def sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    """
    Compute the L1 norm of all gate values in every PrunableLinear layer.

    Args:
        model: The SelfPruningNet instance (must be on the correct device).

    Returns:
        A scalar tensor (differentiable – gradients flow back to gate_scores).
    """
    device = next(model.parameters()).device
    l1 = torch.tensor(0.0, device=device)

    for layer in model.prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)   # gates ∈ (0, 1)
        l1 = l1 + gates.sum()                      # L1 = sum of absolute values

    return l1
