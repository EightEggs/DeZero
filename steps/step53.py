if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from dezero.datasets import MNIST, DataLoader
from dezero import MLP, AdamW, softmax_cross_entropy, Config, accuracy, relu, cuda
from dezero.utils import CACHE_DIR

np.random.seed(0)

# ----------------- 超参 -----------------
max_epoch = 20
batch_size = 200
hidden_size = (1000, 100, 10)
lr = 0.002

# ----------------- 数据 -----------------
train_set = MNIST(train=True)
test_set = MNIST(train=False)
# train_set.show(3, 3)

train_loader = DataLoader(train_set, batch_size, shuffle=True)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

# ----------------- 模型 -----------------
model = MLP(hidden_size, activation=relu)
optimizer = AdamW(alpha=lr).setup(model)

# ----------------- 训练 -----------------
train_loss_hist, train_acc_hist = [], []
test_loss_hist, test_acc_hist = [], []

train_loader.to_gpu()
test_loader.to_gpu()
model.to_gpu()

for epoch in range(max_epoch):
    # 训练
    sum_loss = sum_correct = sum_n = 0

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

    train_loss = sum_loss / sum_n
    train_acc = sum_correct / sum_n

    # 测试
    with Config.no_backprop():
        sum_loss = sum_correct = sum_n = 0

        for x_batch, t_batch in test_loader:
            y = model(x_batch)
            loss = softmax_cross_entropy(y, t_batch)
            acc = accuracy(y, t_batch)

            sum_loss += float(loss.data) * len(t_batch)
            sum_correct += float(acc) * len(t_batch)
            sum_n += len(t_batch)

        test_loss = sum_loss / sum_n
        test_acc = sum_correct / sum_n

    train_loss_hist.append(train_loss)
    train_acc_hist.append(train_acc)
    test_loss_hist.append(test_loss)
    test_acc_hist.append(test_acc)

    print(
        f"epoch {epoch + 1:>2}/{max_epoch} | "
        f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
        f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
    )

# ----------------- 最终结果 -----------------
print(
    f"Final | train_loss={train_loss_hist[-1]:.4f} "
    f"train_acc={train_acc_hist[-1]:.4f} | "
    f"test_loss={test_loss_hist[-1]:.4f} "
    f"test_acc={test_acc_hist[-1]:.4f}"
)

# ----------------- 保存与加载权重 -----------------
weight_name = "mnist_mlp.npz"
model.save_weights(weight_name)  # 默认保存到 dezero/.tmp/mnist_mlp.npz
print(f"Weights saved to: {CACHE_DIR / weight_name}")

restored_model = MLP(hidden_size, activation=relu)
restored_model.to_gpu()
restored_model.load_weights(weight_name)  # 默认 strict=True
print("Weights loaded into a new MLP model.")

# 用加载权重后的模型重新评估测试集
with Config.no_backprop():
    sum_correct = sum_n = 0
    for x_batch, t_batch in test_loader:
        y = restored_model(x_batch)
        acc = accuracy(y, t_batch)
        sum_correct += float(acc) * len(t_batch)
        sum_n += len(t_batch)
loaded_test_acc = sum_correct / sum_n
print(f"Loaded model test_acc={loaded_test_acc:.4f}")

# ----------------- 曲线 -----------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
epochs = range(1, max_epoch + 1)

ax = axes[0]
ax.plot(epochs, train_loss_hist, marker="o", label="train loss")
ax.plot(epochs, test_loss_hist, marker="o", label="test loss")
ax.set_xlabel("epoch")
ax.set_ylabel("avg loss")
ax.set_title("MNIST loss")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(epochs, train_acc_hist, marker="o", label="train acc")
ax.plot(epochs, test_acc_hist, marker="o", label="test acc")
ax.set_xlabel("epoch")
ax.set_ylabel("accuracy")
ax.set_title("MNIST accuracy")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()


# ----------------- 预测样例 -----------------
with Config.no_backprop():
    x_batch, t_batch = next(iter(test_loader))
    y_pred = restored_model(x_batch).data.argmax(axis=1)

x_display = cuda.as_numpy(x_batch.reshape(-1, 28, 28))

fig2, axes = plt.subplots(4, 5, figsize=(12, 8))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(x_display[i], cmap="gray")
    ok = y_pred[i] == t_batch[i]
    ax.set_title(
        f"pred={y_pred[i]} true={t_batch[i]} {'✓' if ok else '✗'}",
        fontsize=9,
        color="green" if ok else "red",
    )
    ax.axis("off")
fig2.suptitle("MNIST test predictions (loaded weights)")
fig2.tight_layout()
plt.show()
