"""
plot.py
=======
Visualization – Gate Value Distribution

Plots a histogram of final gate values for every trained model (one per λ).
A successful run shows:
  • A large spike near 0  → pruned weights
  • A smaller cluster near 0.5–1.0 → surviving (active) weights
"""

import matplotlib.pyplot as plt
import numpy as np
import os


def plot_gate_distribution(results: list, save_path: str = "outputs/gate_distribution.png"):
    """
    Args:
        results:   List of dicts, each with keys:
                     lam, accuracy, sparsity, gate_values (np.ndarray)
        save_path: Where to save the PNG.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    fig.suptitle("Gate Value Distributions — Self-Pruning Network",
                 fontsize=14, fontweight='bold', y=1.02)

    for ax, result in zip(axes, results):
        lam      = result['lam']
        gates    = result['gate_values']
        sparsity = result['sparsity']
        acc      = result['accuracy']

        ax.hist(gates, bins=100, color='steelblue', edgecolor='white',
                alpha=0.85, range=(0, 1))

        ax.axvline(x=0.01, color='crimson', linestyle='--', linewidth=1.5,
                   label='Prune threshold (0.01)')

        ax.set_title(
            f"λ = {lam}\nAcc: {acc:.1f}%   Sparsity: {sparsity:.1f}%",
            fontsize=12)
        ax.set_xlabel("Gate Value  (0 = pruned,  1 = fully active)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved → {save_path}")
    plt.close()


def print_results_table(results: list):
    """Print a clean summary table to the terminal."""
    print("\n" + "=" * 52)
    print("  RESULTS SUMMARY")
    print("=" * 52)
    print(f"  {'Lambda':<14} {'Test Accuracy':<18} {'Sparsity (%)'}")
    print("  " + "-" * 48)
    for r in results:
        print(f"  {r['lam']:<14} {r['accuracy']:<18.2f} {r['sparsity']:.1f}")
    print("=" * 52)
