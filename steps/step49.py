if "__file__" in globals():
    import os, sys
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from dezero.datasets import Spiral
from dezero import MLP, SGD, softmax_cross_entropy, Config

np.random.seed(0)

# ----------------- 数据 -----------------
train_set = Spiral(train=True)
N = len(train_set)

x_all = train_set.data
t_all = train_set.label

print(f"N={N}, x.shape={x_all.shape}, t.shape={t_all.shape}, "
      f"t.dtype={t_all.dtype}, classes={np.unique(t_all)}")

# ----------------- 超参 -----------------
max_epoch = 1000
batch_size = 30
hidden_size = 10
lr = 0.8

model = MLP((hidden_size, 3))
optimizer = SGD(lr).setup(model)
max_iter = int(np.ceil(N / batch_size))

# ----------------- 训练 -----------------
loss_history = []
for epoch in range(max_epoch):
    index = np.random.permutation(N)
    sum_loss = 0.0

    for i in range(max_iter):
        batch_index = index[i * batch_size : (i + 1) * batch_size]
        batch = [train_set[j] for j in batch_index]
        batch_x, batch_t = map(np.stack, zip(*batch))

        y = model(batch_x)
        loss = softmax_cross_entropy(y, batch_t)

        model.cleargrads()
        loss.backward()
        optimizer.update()

        sum_loss += float(loss.data) * len(batch_t)

    avg_loss = sum_loss / N
    loss_history.append(avg_loss)

    if epoch % 100 == 0 or epoch == max_epoch - 1:
        print(f"epoch {epoch:>4}: loss = {avg_loss:.4f}")

# ----------------- 评估 -----------------
y_pred_all = model(x_all).data.argmax(axis=1)
train_acc = float((y_pred_all == t_all).mean())
print(f"Final train accuracy = {train_acc:.4f}")

# ----------------- 决策边界 -----------------
x_min, x_max = x_all[:, 0].min() - 0.5, x_all[:, 0].max() + 0.5
y_min, y_max = x_all[:, 1].min() - 0.5, x_all[:, 1].max() + 0.5
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200),
)
grid = np.stack([xx.ravel(), yy.ravel()], axis=1)

# 网格预测时关闭 backprop，避免建无用图
old_flag = Config.enable_backprop
Config.enable_backprop = False
try:
    pred_grid = model(grid).data.argmax(axis=1).reshape(xx.shape)
finally:
    Config.enable_backprop = old_flag

# ----------------- 绘图 -----------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

colors = ["#440154", "#31688e", "#35b779"]

# 子图 1：决策边界 + 散点
ax = axes[0]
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
    idx = t_all == c
    ax.scatter(
        x_all[idx, 0], x_all[idx, 1],
        s=25, edgecolors="k", linewidths=0.3,
        color=colors[c], label=f"class {c}",
    )
ax.set_xlabel("x0")
ax.set_ylabel("x1")
ax.set_title(f"Decision boundary (train acc = {train_acc:.3f})")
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
