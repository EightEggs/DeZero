if "__file__" in globals():
    import os, sys
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from dezero.datasets import get_spiral
from dezero import MLP, SGD, softmax_cross_entropy, Config

np.random.seed(0)

# ----------------- 数据 -----------------
x, t = get_spiral(train=True)
print(f"x.shape = {x.shape}, t.shape = {t.shape}, "
      f"classes = {np.unique(t)}")

# ----------------- 超参 -----------------
max_epoch = 1000
batch_size = 30
hidden_size = 10
lr = 0.8

model = MLP((hidden_size, 3))
optimizer = SGD(lr).setup(model)
max_iter = int(np.ceil(len(x) / batch_size))

# ----------------- 训练 -----------------
loss_history = []
for epoch in range(max_epoch):
    index = np.random.permutation(len(x))
    sum_loss = 0.0

    for i in range(max_iter):
        batch_index = index[i * batch_size : (i + 1) * batch_size]
        batch_x = x[batch_index]
        batch_t = t[batch_index]

        y = model(batch_x)
        loss = softmax_cross_entropy(y, batch_t)
        model.cleargrads()
        loss.backward()
        optimizer.update()

        sum_loss += float(loss.data) * len(batch_t)

    avg_loss = sum_loss / len(x)
    loss_history.append(avg_loss)

    if epoch % 100 == 0 or epoch == max_epoch - 1:
        print(f"epoch {epoch:>3}: loss = {avg_loss:.4f}")

# ----------------- 评估 -----------------
y_pred = model(x).data.argmax(axis=1)
acc = float((y_pred == t).mean())
print(f"Final train accuracy = {acc:.4f}")

# ----------------- 决策边界 -----------------
x_min, x_max = x[:, 0].min() - 0.5, x[:, 0].max() + 0.5
y_min, y_max = x[:, 1].min() - 0.5, x[:, 1].max() + 0.5
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200),
)
grid = np.stack([xx.ravel(), yy.ravel()], axis=1)

with Config.no_backprop():
    pred_grid = model(grid).data.argmax(axis=1).reshape(xx.shape)

# ----------------- 绘图 -----------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 子图 1：决策边界 + 散点
ax = axes[0]
colors = ["#440154", "#31688e", "#35b779"]
ax.contourf(
    xx, yy, pred_grid,
    levels=[-0.5, 0.5, 1.5, 2.5],
    colors=colors, alpha=0.35,
)
ax.contour(
    xx, yy, pred_grid,
    levels=[0.5, 1.5], colors="k", linewidths=0.8,
)
for c in range(3):
    idx = t == c
    ax.scatter(
        x[idx, 0], x[idx, 1],
        s=25, edgecolors="k", linewidths=0.3,
        color=colors[c], label=f"class {c}",
    )
ax.set_xlabel("x0")
ax.set_ylabel("x1")
ax.set_title(f"Decision boundary (train acc = {acc:.3f})")
ax.legend(loc="best")
ax.grid(alpha=0.3)

# 子图 2：loss 曲线
ax = axes[1]
ax.plot(loss_history, lw=1.2)
ax.set_xlabel("epoch")
ax.set_ylabel("avg loss")
ax.set_title("Training loss")
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("spiral_result.png", dpi=120)
plt.show()