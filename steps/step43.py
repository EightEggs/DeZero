if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import time
import numpy as np
import matplotlib.pyplot as plt
from dezero import Variable, Function, linear, mean_squared_error


class Sigmoid(Function):
    def forward(self, x):
        y = np.tanh(x * 0.5) * 0.5 + 0.5
        return y

    def backward(self, gy):
        y = self.outputs[0]()
        gx = gy * y * (1 - y)
        return gx


def sigmoid(x):
    return Sigmoid()(x)


def main():
    np.random.seed(0)
    x_np = np.random.rand(100, 1)
    y_np = np.sin(2 * np.pi * x_np) + np.random.rand(100, 1)
    x, y = Variable(x_np), Variable(y_np)

    I, H, O = 1, 10, 1
    W1 = Variable(0.01 * np.random.randn(I, H))
    b1 = Variable(np.zeros(H))
    W2 = Variable(0.01 * np.random.randn(H, O))
    b2 = Variable(np.zeros(O))
    params = [W1, b1, W2, b2]

    def predict(x):
        y = linear(x, W1, b1)
        y = sigmoid(y)
        y = linear(y, W2, b2)
        return y

    lr = 0.1
    iters = 20000
    log_every = 1000

    losses = []
    t0 = time.time()

    print("=" * 68)
    print(f"MLP: {I} -> {H} -> {O}   lr={lr}   iters={iters}")
    print("=" * 68)
    print(f"{'step':>6} | {'loss':>12} | {'|grad|':>10} | {'elapsed':>8}")
    print("-" * 68)

    for i in range(iters):
        y_pred = predict(x)
        loss = mean_squared_error(y, y_pred)

        for p in params:
            p.cleargrad()
        loss.backward()

        grad_norm = float(np.sqrt(sum(float(np.sum(p.grad.data ** 2)) for p in params)))
        for p in params:
            p.data -= lr * p.grad.data

        losses.append(float(loss.data))

        if i % log_every == 0 or i == iters - 1:
            elapsed = time.time() - t0
            print(f"{i:>6} | {float(loss.data):>12.6f} | {grad_norm:>10.6f} | {elapsed:>7.2f}s")

    print("=" * 68)
    print(f"Training done in {time.time() - t0:.2f}s")
    print(f"Final loss : {losses[-1]:.6f}")
    print(f"W1 shape   : {W1.shape},  W2 shape: {W2.shape}")
    print(f"b1 mean    : {float(np.mean(b1.data)):.4f},  b2: {float(b2.data.ravel()[0]):.4f}")
    print("=" * 68)

    # ---------------- 绘图 ----------------
    x_line = np.linspace(0, 1, 500).reshape(-1, 1)
    y_line = predict(Variable(x_line)).data

    _, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.scatter(x_np.ravel(), y_np.ravel(), s=18, alpha=0.6, label="train data")
    ax.plot(x_line.ravel(), y_line.ravel(), color="red", linewidth=2, label="MLP fit")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("MLP Regression Fit")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(losses, linewidth=1, alpha=0.8)
    ax.set_xlabel("iteration")
    ax.set_ylabel("MSE loss")
    ax.set_title("Training Loss")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()