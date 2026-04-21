"""
main.py
=======
Entry point – run this file to train and evaluate the self-pruning network.

Usage:
    python main.py

What it does:
  1. Loads CIFAR-10
  2. Trains one model per lambda value  (low / medium / high)
  3. Prints a results table
  4. Saves a gate-distribution plot to outputs/gate_distribution.png
"""

import torch
import torch.optim as optim
import os

from data_loader import get_cifar10_loaders
from model       import SelfPruningNet
from trainer     import train_one_epoch, evaluate, compute_sparsity, get_all_gates
from plot        import plot_gate_distribution, print_results_table


# ── Config ────────────────────────────────────────────────────────────
LAMBDA_VALUES = [1e-5, 1e-4, 1e-3]   # low, medium, high sparsity pressure
EPOCHS        = 20                    # increase to 40–50 for better accuracy
BATCH_SIZE    = 128
LEARNING_RATE = 1e-3
# ─────────────────────────────────────────────────────────────────────


def run_experiment(lam: float, train_loader, test_loader, device):
    """Train one model with the given lambda and return result dict."""

    print(f"\n{'='*55}")
    print(f"  Training  λ = {lam}")
    print(f"{'='*55}")

    model     = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(1, EPOCHS + 1):
        total_l, cls_l, sp_l = train_one_epoch(
            model, train_loader, optimizer, lam, device)
        acc      = evaluate(model, test_loader, device)
        sparsity = compute_sparsity(model)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:2d}/{EPOCHS} | "
                  f"Loss: {total_l:.4f}  (cls={cls_l:.4f}  sp={sp_l:.2f}) | "
                  f"Acc: {acc:.2f}%  Sparsity: {sparsity:.1f}%")

    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = compute_sparsity(model)
    gate_values    = get_all_gates(model)

    print(f"\n  ✓ Final Accuracy : {final_acc:.2f}%")
    print(f"  ✓ Sparsity Level : {final_sparsity:.1f}%")

    return {
        'lam':         lam,
        'accuracy':    final_acc,
        'sparsity':    final_sparsity,
        'gate_values': gate_values,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs("outputs", exist_ok=True)

    train_loader, test_loader = get_cifar10_loaders(batch_size=BATCH_SIZE)

    all_results = []
    for lam in LAMBDA_VALUES:
        result = run_experiment(lam, train_loader, test_loader, device)
        all_results.append(result)

    # Summary
    print_results_table(all_results)

    best = max(all_results, key=lambda r: r['accuracy'])
    print(f"\n  Best model → λ = {best['lam']}  "
          f"Acc: {best['accuracy']:.2f}%  Sparsity: {best['sparsity']:.1f}%")

    # Gate distribution plot
    plot_gate_distribution(all_results, save_path="outputs/gate_distribution.png")

    print("\nAll done! Check the outputs/ folder for the plot.")


if __name__ == "__main__":
    main()
