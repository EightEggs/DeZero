if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from dezero.datasets import Spiral, DataLoader
from dezero import MLP, Adam, softmax_cross_entropy, Config, accuracy, relu

np.random.seed(0)

# ----------------- 数据 -----------------
train_set = Spiral(train=True)
test_set = Spiral(train=False)

train_loader = DataLoader(train_set, batch_size=30, shuffle=True)
test_loader = DataLoader(test_set, batch_size=30, shuffle=False)

# 全量数据用于绘图/最终评估
x_train, t_train = train_set.data, train_set.label
x_test, t_test = test_set.data, test_set.label
print(
    f"train: {x_train.shape}, test: {x_test.shape}, "
    f"t.dtype={t_train.dtype}, classes={np.unique(t_train)}"
)

# ----------------- 超参 -----------------
max_epoch = 500
hidden_size = 100
lr = 0.002

model = MLP((hidden_size, 3), activation=relu)
optimizer = Adam(alpha=lr).setup(model)

# ----------------- 训练 -----------------
train_loss_hist = []
test_loss_hist = []
train_acc_hist = []
test_acc_hist = []

for epoch in range(max_epoch):
    sum_loss = 0.0
    sum_correct = 0
    sum_n = 0

    for x_batch, t_batch in train_loader:
        y = model(x_batch)
        loss = softmax_cross_entropy(y, t_batch)

        model.cleargrads()
        loss.backward()
        optimizer.update()

        acc = accuracy(y, t_batch)
        sum_loss += float(loss.data) * len(t_batch)
        sum_correct += float(acc) * len(t_batch)
        sum_n += len(t_batch)

    avg_loss = sum_loss / sum_n
    train_acc = sum_correct / sum_n

    with Config.no_backprop():
        test_loss_sum = 0.0
        test_correct = 0
        test_n = 0
        for x_batch, t_batch in test_loader:
            y = model(x_batch)
            loss = softmax_cross_entropy(y, t_batch)
            acc = accuracy(y, t_batch)

            test_loss_sum += float(loss.data) * len(t_batch)
            test_correct += float(acc) * len(t_batch)
            test_n += len(t_batch)

        test_loss = test_loss_sum / test_n
        test_acc = test_correct / test_n

    train_loss_hist.append(avg_loss)
    test_loss_hist.append(test_loss)
    train_acc_hist.append(train_acc)
    test_acc_hist.append(test_acc)

    if epoch % 50 == 0 or epoch == max_epoch - 1:
        print(
            f"epoch {epoch:>4} | train_loss={avg_loss:.4f} "
            f"| test_loss={test_loss:.4f} "
            f"| train_acc={train_acc:.4f} | test_acc={test_acc:.4f}"
        )

# ----------------- 最终评估 -----------------
with Config.no_backprop():
    final_train_acc = float(accuracy(model(x_train), t_train))
    final_test_acc = float(accuracy(model(x_test), t_test))
    final_train_loss = float(
        softmax_cross_entropy(model(x_train), t_train).data
    )
    final_test_loss = float(
        softmax_cross_entropy(model(x_test), t_test).data
    )

print(
    f"Final | train_loss={final_train_loss:.4f} | test_loss={final_test_loss:.4f} "
    f"| train_acc={final_train_acc:.4f} | test_acc={final_test_acc:.4f}"
)

# ----------------- 决策边界 -----------------
x_min, x_max = x_train[:, 0].min() - 0.5, x_train[:, 0].max() + 0.5
y_min, y_max = x_train[:, 1].min() - 0.5, x_train[:, 1].max() + 0.5
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200),
)
grid = np.stack([xx.ravel(), yy.ravel()], axis=1)

with Config.no_backprop():
    pred_grid = model(grid).data.argmax(axis=1).reshape(xx.shape)

# ----------------- 绘图 -----------------
fig, axes = plt.subplots(2, 2, figsize=(14, 11))

colors = ["#440154", "#31688e", "#35b779"]

# 子图 1：决策边界 + train 散点
ax = axes[0, 0]
ax.contourf(xx, yy, pred_grid, levels=[-0.5, 0.5, 1.5, 2.5], colors=colors, alpha=0.35)
ax.contour(xx, yy, pred_grid, levels=[0.5, 1.5], colors="k", linewidths=0.8)
for c in range(3):
    idx = t_train == c
    ax.scatter(x_train[idx, 0], x_train[idx, 1], s=25, edgecolors="k",
               linewidths=0.3, color=colors[c], label=f"class {c}")
ax.set_xlabel("x0"); ax.set_ylabel("x1")
ax.set_title(f"Decision boundary (train acc={final_train_acc:.3f})")
ax.legend(loc="best"); ax.grid(alpha=0.3)

# 子图 2：决策边界 + test 散点
ax = axes[0, 1]
ax.contourf(xx, yy, pred_grid, levels=[-0.5, 0.5, 1.5, 2.5], colors=colors, alpha=0.35)
ax.contour(xx, yy, pred_grid, levels=[0.5, 1.5], colors="k", linewidths=0.8)
for c in range(3):
    idx = t_test == c
    ax.scatter(x_test[idx, 0], x_test[idx, 1], s=25, edgecolors="k",
               linewidths=0.3, color=colors[c], label=f"class {c}")
ax.set_xlabel("x0"); ax.set_ylabel("x1")
ax.set_title(f"Decision boundary (test acc={final_test_acc:.3f})")
ax.legend(loc="best"); ax.grid(alpha=0.3)

# 子图 3：loss 曲线（train + test）
ax = axes[1, 0]
ax.plot(train_loss_hist, lw=1.2, label="train loss")
ax.plot(test_loss_hist, lw=1.2, label="test loss")
ax.set_xlabel("epoch"); ax.set_ylabel("avg loss")
ax.set_title("Loss"); ax.legend(); ax.grid(alpha=0.3)

# 子图 4：acc 曲线
ax = axes[1, 1]
ax.plot(train_acc_hist, lw=1.2, label="train acc")
ax.plot(test_acc_hist, lw=1.2, label="test acc")
ax.set_xlabel("epoch"); ax.set_ylabel("accuracy")
ax.set_title("Accuracy"); ax.legend(); ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("spiral_result.png", dpi=120)
plt.show()
