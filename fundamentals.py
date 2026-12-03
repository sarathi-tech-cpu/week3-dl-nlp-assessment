import numpy as np
import torch
import matplotlib.pyplot as plt

def relu(x):
    return np.maximum(0, x)

def relu_deriv(z):
    return (z > 0).astype(float)

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def softmax(logits):
    exp_vals = np.exp(logits - np.max(logits))
    return exp_vals / np.sum(exp_vals)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_prob):
    eps = 1e-15
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))

probs = softmax(np.array([2.0, 1.0, 0.1]))
print(f"softmax([2.0, 1.0, 0.1]) = {np.round(probs, 3)}")

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
loss_pt = (w * 2 + b - 10) ** 2
loss_pt.backward()
print(f"Autograd: w.grad = {w.grad.item()}, b.grad = {b.grad.item()}")

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

def train_xor(lr=0.5, epochs=5000, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 1, (2, 4))
    b1 = np.zeros((1, 4))
    W2 = rng.normal(0, 1, (4, 1))
    b2 = np.zeros((1, 1))
    losses = []

    for _ in range(epochs):
        # forward pass
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        y_hat = sigmoid(z2)

        losses.append(cross_entropy(y, y_hat))

        dz2 = (y_hat - y) / len(X)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * relu_deriv(z1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # update
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    return losses, y_hat.flatten()

losses_good, final_preds = train_xor(lr=0.5, epochs=5000)
print(f"XOR predictions after training: {np.round(final_preds, 2)}")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, lr, title in zip(
    axes,
    [0.01, 0.5, 5.0],
    ["lr = 0.01 (Slow Learning)", "lr = 0.5 (Converges)", "lr = 5.0 (Divergence)"],
):
    loss_hist, _ = train_xor(lr=lr, epochs=5000)
    ax.plot(loss_hist, color="tab:red" if lr == 5.0 else "tab:blue")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("task1_xor_loss.png", dpi=150)
plt.show()

# Dropout, BatchNorm and Early Stopping :
# Dropout: Randomly turns off a fraction of neurons during training so the network doesn't rely on single paths.
# This forces the model to learn redundant features and reduces overfitting.
#
# BatchNorm: Normalizes layer inputs across each mini-batch to keep activations stable around mean 0 and variance 1.
# It speeds up training and lets us use higher learning rates safely.
#
# Early Stopping: Watches validation loss during training and halts when it stops improving for a set patience.
# It saves the best checkpoint before the model starts memorizing training noise.