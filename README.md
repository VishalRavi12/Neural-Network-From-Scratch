# Neural Network From Scratch

A one-hidden-layer neural network implemented from scratch in NumPy, trained to classify MNIST handwritten digits as **even** or **odd** (binary classification).

Built as a course project for EAS574 (Intro to Machine Learning).

## Architecture

```
Input (784) --> Hidden (tanh) --> Output (sigmoid) --> {0, 1}
```

- **Forward**: `Z1 = XW1 + b1`, `A1 = tanh(Z1)`, `Z2 = A1W2 + b2`, `y_hat = sigmoid(Z2)`
- **Loss**: binary cross-entropy (with numerical-stability clipping)
- **Backward**: chain rule by hand — `delta2 = y_hat - y`, `delta1 = (delta2 @ W2.T) * (1 - A1^2)`
- **Optimizer**: full-batch gradient descent
- **Gradient check**: finite differences in float64 to verify backprop

## Setup

```bash
pip install -r requirements.txt
```

MNIST is downloaded automatically on first run via `sklearn.datasets.fetch_openml('mnist_784')`.

## Run

```bash
python neural_network.py
```

This runs:
1. A gradient check on four randomly chosen parameters
2. Training runs for `lr ∈ {0.1, 1.0}` and `hidden_size ∈ {64, 128, 256}`
3. Saves `results.json`, `learning_rate_comparison.png`, `hidden_size_comparison.png`

## Results

Test accuracy across hidden sizes (lr = 1.0, 1000 iterations):

| hidden_size | test_acc |
|---|---|
| 64  | ~0.972 |
| 128 | ~0.978 |
| 256 | ~0.979 |

Gradient-check differences are ~1e-10, confirming backprop is correct.

## Files

- `neural_network.py` — all model code and the experiment runner
- `results.json` — machine-readable experiment output
- `learning_rate_comparison.png` — loss curves for lr = 0.1 vs 1.0
- `hidden_size_comparison.png` — loss curves for hidden sizes 64/128/256
- `report.pdf` — writeup
