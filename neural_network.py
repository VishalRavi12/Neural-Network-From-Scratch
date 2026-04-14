import numpy as np
import json
import time

# Core Functions

def sigmoid(z):
    """Numerically stable sigmoid activation."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def forward(X, W1, b1, W2, b2):
    """
    Forward pass through the network.

    Args:
        X: Input data, shape (n_samples, 784)
        W1: Hidden weights, shape (784, hidden_size)
        b1: Hidden biases, shape (hidden_size,)
        W2: Output weights, shape (hidden_size, 1)
        b2: Output bias, shape (1,)

    Returns:
        y_hat: Predictions, shape (n_samples, 1)
        cache: Tuple (Z1, A1, Z2) for backprop
    """
    # Hidden layer
    Z1 = X @ W1 + b1          # (n, hidden_size)
    A1 = np.tanh(Z1)          # (n, hidden_size)

    # Output layer
    Z2 = A1 @ W2 + b2         # (n, 1)
    y_hat = sigmoid(Z2)       # (n, 1)

    cache = (Z1, A1, Z2)
    return y_hat, cache


def compute_loss(y_true, y_hat):
    """
    Binary cross-entropy loss.

    Args:
        y_true: Labels, shape (n_samples, 1)
        y_hat: Predictions, shape (n_samples, 1)

    Returns:
        loss: Scalar
    """
    eps = 1e-7
    y_hat_clipped = np.clip(y_hat, eps, 1.0 - eps)
    loss = -np.mean(y_true * np.log(y_hat_clipped) + (1 - y_true) * np.log(1 - y_hat_clipped))
    return loss


def backward(X, y, y_hat, cache, W2):
    """
    Backward pass to compute gradients.

    Args:
        X, y, y_hat: Data and predictions
        cache: (Z1, A1, Z2) from forward pass
        W2: Output weights (needed for backprop)

    Returns:
        grads: Dict with 'dW1', 'db1', 'dW2', 'db2'
    """
    Z1, A1, Z2 = cache
    n = np.float32(X.shape[0])

    # Output layer error
    delta2 = y_hat - y                              # (n, 1)

    # Output layer gradients
    dW2 = (A1.T @ delta2) / n                       # (hidden_size, 1)
    db2 = np.sum(delta2, axis=0) / n                # (1,)

    # Hidden layer error (backpropagation)
    delta1 = (delta2 @ W2.T) * (1 - A1 ** 2)       # (n, hidden_size)

    # Hidden layer gradients
    dW1 = (X.T @ delta1) / n                        # (784, hidden_size)
    db1 = np.sum(delta1, axis=0) / n                # (hidden_size,)

    grads = {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2}
    return grads


def train(X, y, hidden_size=64, learning_rate=0.1, iterations=1000):
    """
    Train the neural network.

    Returns:
        W1, b1, W2, b2: Trained parameters
        losses: List of loss values per iteration
    """
    n_features = X.shape[1]

    # Weight initialization
    np.random.seed(42)
    W1 = np.random.randn(n_features, hidden_size).astype(np.float32) * 0.01
    b1 = np.zeros(hidden_size, dtype=np.float32)
    W2 = np.random.randn(hidden_size, 1).astype(np.float32) * 0.01
    b2 = np.zeros(1, dtype=np.float32)

    losses = []

    for i in range(iterations):
        # Forward pass
        y_hat, cache = forward(X, W1, b1, W2, b2)

        # Compute loss
        loss = compute_loss(y, y_hat)
        losses.append(loss)

        # Backward pass
        grads = backward(X, y, y_hat, cache, W2)

        # Gradient descent update (keep float32)
        lr = np.float32(learning_rate)
        W1 -= lr * grads['dW1']
        b1 -= lr * grads['db1']
        W2 -= lr * grads['dW2']
        b2 -= lr * grads['db2']

        if (i + 1) % 100 == 0:
            y_pred = (y_hat > 0.5).astype(np.float32)
            acc = np.mean(y_pred == y)
            print(f"Iteration {i+1}/{iterations} | Loss: {loss:.6f} | Train Acc: {acc:.4f}")

    return W1, b1, W2, b2, losses


# Gradient Checking

def gradient_check(X, y, W1, b1, W2, b2, param_name, i, j, epsilon=1e-7):
    """
    Compare analytical gradient to numerical gradient for one element.
    Uses float64 copies for numerical precision in finite differences.

    Args:
        X, y: Data
        W1, b1, W2, b2: Current parameters
        param_name: 'W1', 'b1', 'W2', or 'b2'
        i, j: Indices of the element to check (j=None for biases)
        epsilon: Perturbation size

    Returns:
        analytical: Gradient from backprop
        numerical: Gradient from finite differences
        difference: |analytical - numerical|
    """
    X64 = X.astype(np.float64)
    y64 = y.astype(np.float64)
    W1_64 = W1.astype(np.float64)
    b1_64 = b1.astype(np.float64)
    W2_64 = W2.astype(np.float64)
    b2_64 = b2.astype(np.float64)

    params = {'W1': W1_64, 'b1': b1_64, 'W2': W2_64, 'b2': b2_64}
    param = params[param_name]

    # Save original value
    if j is not None:
        original = param[i, j].copy()
    else:
        original = param[i].copy()

    # Compute loss with +epsilon
    if j is not None:
        param[i, j] = original + epsilon
    else:
        param[i] = original + epsilon
    y_hat_plus, _ = forward(X64, W1_64, b1_64, W2_64, b2_64)
    loss_plus = compute_loss(y64, y_hat_plus)

    # Compute loss with -epsilon
    if j is not None:
        param[i, j] = original - epsilon
    else:
        param[i] = original - epsilon
    y_hat_minus, _ = forward(X64, W1_64, b1_64, W2_64, b2_64)
    loss_minus = compute_loss(y64, y_hat_minus)

    if j is not None:
        param[i, j] = original
    else:
        param[i] = original

    # Numerical gradient
    numerical = (loss_plus - loss_minus) / (2 * epsilon)

    # Analytical gradient
    y_hat, cache = forward(X64, W1_64, b1_64, W2_64, b2_64)
    grads = backward(X64, y64, y_hat, cache, W2_64)

    grad_key = 'd' + param_name
    if j is not None:
        analytical = grads[grad_key][i, j]
    else:
        analytical = grads[grad_key][i]

    difference = abs(analytical - numerical)
    return analytical, numerical, difference

# Helper Functions

def get_peak_memory_mb():
    """Return current memory usage in MB (Windows compatible)."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_maxrss / (1024 * 1024)


def compute_accuracy(X, y, W1, b1, W2, b2):
    """Compute classification accuracy."""
    y_hat, _ = forward(X, W1, b1, W2, b2)
    y_pred = (y_hat > 0.5).astype(np.float32)
    return np.mean(y_pred == y)


def load_and_preprocess_data():
    """Load MNIST and preprocess for even/odd classification."""
    from sklearn.datasets import fetch_openml

    print("Loading MNIST dataset...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X_all = mnist.data.astype(np.float32)
    y_digits = mnist.target.astype(np.int32)

    # Normalize to [0, 1]
    X_all = X_all / 255.0

    # Convert to binary even/odd labels
    y_all = (y_digits % 2 == 0).astype(np.float32).reshape(-1, 1)

    # Train/test split
    X_train = X_all[:60000]
    y_train = y_all[:60000]
    X_test = X_all[60000:]
    y_test = y_all[60000:]

    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_test:  {X_test.shape},  y_test:  {y_test.shape}")
    print(f"Train even ratio: {y_train.mean():.4f}")
    print(f"Test  even ratio: {y_test.mean():.4f}")

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    X_train, y_train, X_test, y_test = load_and_preprocess_data()

    print("Gradient Check")

    X_subset = X_train[:1000]
    y_subset = y_train[:1000]

    np.random.seed(42)
    hidden_size_gc = 64
    W1_gc = np.random.randn(784, hidden_size_gc).astype(np.float32) * 0.01
    b1_gc = np.zeros(hidden_size_gc, dtype=np.float32)
    W2_gc = np.random.randn(hidden_size_gc, 1).astype(np.float32) * 0.01
    b2_gc = np.zeros(1, dtype=np.float32)

    # Train a few steps so gradients are non-trivial
    for _ in range(10):
        y_hat_gc, cache_gc = forward(X_subset, W1_gc, b1_gc, W2_gc, b2_gc)
        grads_gc = backward(X_subset, y_subset, y_hat_gc, cache_gc, W2_gc)
        W1_gc -= 0.1 * grads_gc['dW1']
        b1_gc -= 0.1 * grads_gc['db1']
        W2_gc -= 0.1 * grads_gc['dW2']
        b2_gc -= 0.1 * grads_gc['db2']

    checks = [
        ('W1', 100, 30),
        ('W1', 500, 50),
        ('W2', 30, 0),
        ('b1', 10, None),
    ]

    gradient_check_results = {}
    print(f"\n{'Parameter':<15} {'Analytical':>15} {'Numerical':>15} {'Difference':>15}")

    for param_name, i, j in checks:
        analytical, numerical, diff = gradient_check(
            X_subset, y_subset, W1_gc, b1_gc, W2_gc, b2_gc,
            param_name, i, j
        )
        label = f"{param_name}[{i},{j}]" if j is not None else f"{param_name}[{i}]"
        print(f"{label:<15} {analytical:>15.10e} {numerical:>15.10e} {diff:>15.10e}")

        key = f"{param_name}_{i}_{j}" if j is not None else f"{param_name}_{i}"
        gradient_check_results[key] = diff

    all_pass = all(d < 1e-5 for d in gradient_check_results.values())
    print(f"\nAll gradient checks pass (< 1e-5): {all_pass}")

    # 3. Train all experiments
    learning_rates = [0.1, 1.0]
    hidden_sizes = [64, 128, 256]
    best_lr = 1.0
    num_iterations = 1000

    lr_losses = {}       # lr = losses list (for LR comparison plot)
    hs_losses = {}       # hs = losses list (for hidden size comparison plot)
    all_results = {}     # hs = metrics dict (for results.json)

    # Run 1: lr=0.1, hs=64 (only for LR comparison plot)
    print("RUN 1: lr=0.1, hidden_size=64")
    t0 = time.time()
    W1_r, b1_r, W2_r, b2_r, losses_r = train(
        X_train, y_train, hidden_size=64, learning_rate=0.1, iterations=num_iterations
    )
    elapsed = time.time() - t0
    train_acc = compute_accuracy(X_train, y_train, W1_r, b1_r, W2_r, b2_r)
    test_acc = compute_accuracy(X_test, y_test, W1_r, b1_r, W2_r, b2_r)
    print(f"  Time: {elapsed:.1f}s | Final loss: {losses_r[-1]:.6f}")
    print(f"  Train acc: {train_acc:.4f} | Test acc: {test_acc:.4f}")
    lr_losses[0.1] = losses_r

    # Runs 2-4: lr=1.0 with hidden_size=64, 128, 256
    for hs in hidden_sizes:
        print(f"RUN: lr={best_lr}, hidden_size={hs}")
        t0 = time.time()

        W1_r, b1_r, W2_r, b2_r, losses_r = train(
            X_train, y_train, hidden_size=hs, learning_rate=best_lr, iterations=num_iterations
        )

        elapsed = time.time() - t0
        peak_mem = get_peak_memory_mb()

        train_loss = losses_r[-1]
        train_acc = compute_accuracy(X_train, y_train, W1_r, b1_r, W2_r, b2_r)
        test_acc = compute_accuracy(X_test, y_test, W1_r, b1_r, W2_r, b2_r)

        print(f"  Time: {elapsed:.1f}s | Final loss: {train_loss:.6f}")
        print(f"  Train acc: {train_acc:.4f} | Test acc: {test_acc:.4f}")
        print(f"  Peak memory: {peak_mem:.1f} MB")

        all_results[str(hs)] = {
            "train_loss": round(float(train_loss), 6),
            "train_acc": round(float(train_acc), 4),
            "test_acc": round(float(test_acc), 4),
            "peak_memory_mb": round(float(peak_mem), 1)
        }
        hs_losses[hs] = losses_r

        # Reuse hs=64 result for LR comparison plot
        if hs == 64:
            lr_losses[best_lr] = losses_r

    # 4. Generate plots
    # Plot 1: Learning rate comparison
    plt.figure(figsize=(10, 6))
    for lr in learning_rates:
        plt.plot(lr_losses[lr], label=f'lr={lr}')
    plt.xlabel('Iteration')
    plt.ylabel('Binary Cross-Entropy Loss')
    plt.title('Learning Rate Comparison (hidden_size=64)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('learning_rate_comparison.png', dpi=150)
    plt.close()
    print("\nSaved: learning_rate_comparison.png")

    # Plot 2: Hidden size comparison
    plt.figure(figsize=(10, 6))
    for hs in hidden_sizes:
        plt.plot(hs_losses[hs], label=f'hidden_size={hs}')
    plt.xlabel('Iteration')
    plt.ylabel('Binary Cross-Entropy Loss')
    plt.title(f'Hidden Layer Width Comparison (lr={best_lr})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('hidden_size_comparison.png', dpi=150)
    plt.close()
    print("Saved: hidden_size_comparison.png")

    # 5. Save results

    results_json = {
        "learning_rates_tested": learning_rates,
        "hidden_sizes_tested": hidden_sizes,
        "results": all_results,
        "gradient_check": gradient_check_results
    }

    with open('results.json', 'w') as f:
        json.dump(results_json, f, indent=4)

    print("Saved: results.json")
    print("All Experiments Complete")
