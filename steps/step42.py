if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from dezero import Variable, matmul, mean_squared_error

np.random.seed(0)
x = np.random.rand(100, 1)
y = 2 * x + 5 + np.random.rand(100, 1)
x, y = Variable(x), Variable(y)

W = Variable(np.zeros((1, 1)))
b = Variable(np.zeros(1))


def predict(x):
    y = matmul(x, W) + b
    return y


if __name__ == "__main__":
    lr = 0.1
    iters = 100
    losses = []

    for i in range(iters):
        y_pred = predict(x)
        loss = mean_squared_error(y, y_pred)

        W.cleargrad()
        b.cleargrad()
        loss.backward()

        W.data -= lr * W.grad.data
        b.data -= lr * b.grad.data

        losses.append(float(loss.data))
        print(f"step {i}: W={W}, b={b}, loss={loss}")

    x_np = x.data.ravel()
    y_np = y.data.ravel()

    y_fit = W.data.ravel()[0] * x_np + b.data.ravel()[0]

    plt.figure(0, figsize=(8, 5))
    plt.scatter(x_np, y_np, s=12, alpha=0.6, label="data")
    plt.plot(
        x_np,
        y_fit,
        color="red",
        linewidth=2,
        label=f"fit: y={W.data.ravel()[0]:.3f}x+{b.data.ravel()[0]:.3f}",
    )
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Linear Regression Fit")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.figure(1, figsize=(6, 4))
    plt.plot(losses)
    plt.xlabel("iteration")
    plt.ylabel("loss")
    plt.title("Training Loss")
    plt.yscale("log")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
