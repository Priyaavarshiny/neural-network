# Self-Pruning Neural Network — Tredence AI Internship Case Study

A PyTorch implementation of a feed-forward neural network that **dynamically prunes its own weights during training** using learnable gate parameters and L1 sparsity regularization, evaluated on CIFAR-10.

---

## Project Structure

```
self_pruning_nn/
├── prunable_network.py   # All code: PrunableLinear, model, training, evaluation
├── REPORT.md             # Written analysis and results
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

---

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/self-pruning-nn.git
cd self-pruning-nn

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the experiment
python prunable_network.py
```

CIFAR-10 will be downloaded automatically on the first run.

---

## What It Does

| Component | Description |
|---|---|
| `PrunableLinear` | Custom linear layer with a learnable `gate_scores` tensor (same shape as weights). Gates = sigmoid(gate_scores). Pruned weights = weight × gates. |
| Sparsity Loss | L1 norm of all gate values summed across all prunable layers. Encourages gates to collapse to exactly zero. |
| Total Loss | `CrossEntropy + λ × SparsityLoss` |
| Evaluation | Reports Test Accuracy and Sparsity Level (% of gates < 0.01) for λ ∈ {1e-5, 1e-4, 1e-3} |

---

## Results

See [REPORT.md](REPORT.md) for the full analysis, results table, and explanation of why L1 promotes sparsity over L2.

---

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- matplotlib
- numpy
