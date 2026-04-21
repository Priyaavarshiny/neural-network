"""
trainer.py
==========
Part 3 – Training Loop and Evaluation

Functions:
  train_one_epoch  – single epoch of forward + backward with total loss
  evaluate         – test accuracy
  compute_sparsity – % of gates below threshold across whole model
  get_all_gates    – collect all gate values as numpy array
"""

import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

from model import SelfPruningNet
from loss import sparsity_loss


# ── Training ─────────────────────────────────────────────────────────

def train_one_epoch(
    model: SelfPruningNet,
    loader,
    optimizer,
    lam: float,
    device: torch.device,
) -> tuple:
    """
    Train for one full epoch.

    Returns:
        (avg_total_loss, avg_cls_loss, avg_sparsity_loss)
    """
    model.train()
    total_sum = cls_sum = sp_sum = 0.0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        # Forward
        logits = model(inputs)

        # Classification loss (cross-entropy)
        cls_loss = F.cross_entropy(logits, labels)

        # Sparsity regularization (L1 on gates)
        sp_loss = sparsity_loss(model)

        # Combined loss
        loss = cls_loss + lam * sp_loss

        # Backward – gradients flow to both weights AND gate_scores
        loss.backward()
        optimizer.step()

        total_sum += loss.item()
        cls_sum   += cls_loss.item()
        sp_sum    += sp_loss.item()

    n = len(loader)
    return total_sum / n, cls_sum / n, sp_sum / n


# ── Evaluation ───────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: SelfPruningNet, loader, device: torch.device) -> float:
    """Return test accuracy (%)."""
    model.eval()
    correct = total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        preds = model(inputs).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return 100.0 * correct / total


# ── Sparsity Metrics ─────────────────────────────────────────────────

def compute_sparsity(model: SelfPruningNet, threshold: float = 1e-2) -> float:
    """
    Percentage of gates below `threshold` (treated as pruned) across the
    entire model.
    """
    all_gates = get_all_gates(model)
    return float((all_gates < threshold).mean() * 100.0)


def get_all_gates(model: SelfPruningNet) -> np.ndarray:
    """Collect and concatenate all gate values as a flat numpy array."""
    parts = []
    for layer in model.prunable_layers():
        parts.append(layer.get_gates().cpu().numpy().flatten())
    return np.concatenate(parts)
