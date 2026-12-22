if "__file__" in globals():
    import os, sys
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import time
import numpy as np
import matplotlib.pyplot as plt
from dezero import Variable, sigmoid, mean_squared_error
import dezero.layers as L

np.random.seed(0)

# ----------------- 数据 -----------------
x_np = np.random.rand(100, 1)
y_np = np.sin(2 * np.pi * x_np) + np.random.rand(100, 1)
x, y = Variable(x_np), Variable(y_np)

# ----------------- 模型 -----------------
l1 = L.Linear(10)
l2 = L.Linear(1)

def predict(x):
    h = l1(x)
    h = sigmoid(h)
    return l2(h)

# ----------------- 超参 -----------------
lr = 0.1
iters = 20000
log_every = 1000
snapshot_every = 5000

# ----------------- 工具 -----------------
def grad_norm(layer):
    total = 0.0
    for p in layer.params():
        if p.grad is not None:
            total += float(np.sum(p.grad.data ** 2))
    return float(np.sqrt(total))

def param_norm(layer):
    total = 0.0
    for p in layer.params():
        if p.data is not None:
            total += float(np.sum(p.data ** 2))
    return float(np.sqrt(total))

def count_params(layer):
    n = 0
    for p in layer.params():
        if p.data is not None:
            n += p.data.size
    return n

# ----------------- 初始状态 -----------------
print("=" * 78)
print("Initial state")
print("=" * 78)
print(f"l1: out_size={l1.out_size}, in_size={l1.in_size}, "
      f"W={'None' if l1.W.data is None else l1.W.data.shape}, "
      f"b={'None' if l1.b is None else l1.b.data.shape}")
print(f"l2: out_size={l2.out_size}, in_size={l2.in_size}, "
      f"W={'None' if l2.W.data is None else l2.W.data.shape}, "
      f"b={'None' if l2.b is None else l2.b.data.shape}")
print(f"total params (before build) = {count_params(l1) + count_params(l2)}")
print("=" * 78)

# ----------------- 训练 -----------------
losses = []
gn1_hist, gn2_hist = [], []
steps = []
snapshots = {}

t0 = time.time()
for i in range(iters):
    y_pred = predict(x)
    loss = mean_squared_error(y, y_pred)

    l1.cleargrads()
    l2.cleargrads()
    loss.backward()

    # 更新前记录梯度范数
    gn1 = grad_norm(l1)
    gn2 = grad_norm(l2)

    # 参数更新
    for layer in (l1, l2):
        for p in layer.params():
            if p.grad is not None:
                p.data -= lr * p.grad.data

    losses.append(float(loss.data))
    gn1_hist.append(gn1)
    gn2_hist.append(gn2)
    steps.append(i)

    if i % snapshot_every == 0 or i == iters - 1:
        snapshots[i] = y_pred.data.copy()

    if i % log_every == 0 or i == iters - 1:
        elapsed = time.time() - t0
        pn1 = param_norm(l1)
        pn2 = param_norm(l2)
        print(f"{i:>6} | loss={float(loss.data):>10.6f} "
              f"| g1={gn1:>8.4f} g2={gn2:>8.4f} "
              f"| p1={pn1:>6.3f} p2={pn2:>6.3f} "
              f"| t={elapsed:>6.2f}s")

elapsed = time.time() - t0
print("=" * 78)
print(f"Done: {iters} iters in {elapsed:.2f}s "
      f"({elapsed / iters * 1000:.3f} ms/iter)")
print(f"Final loss = {losses[-1]:.6f}")
print(f"l1.W.shape = {l1.W.data.shape}, l1.b.shape = {l1.b.data.shape}")
print(f"l2.W.shape = {l2.W.data.shape}, l2.b.shape = {l2.b.data.shape}")
print(f"total params = {count_params(l1) + count_params(l2)}")
print("=" * 78)

# ----------------- 评估 -----------------
y_pred_np = predict(x).data
mse = float(np.mean((y_np - y_pred_np) ** 2))
rmse = float(np.sqrt(mse))
mae = float(np.mean(np.abs(y_np - y_pred_np)))
print(f"[eval] MSE = {mse:.6f}, RMSE = {rmse:.6f}, MAE = {mae:.6f}")

# ----------------- 绘图 -----------------
order = np.argsort(x_np[:, 0])
x_sorted = x_np[order, 0]

# 图 1：拟合过程
fig1, ax = plt.subplots(figsize=(8, 5))
ax.scatter(x_np[:, 0], y_np[:, 0], s=18, alpha=0.5,
           color='gray', label='data')
snap_keys = sorted(snapshots.keys())
cmap = plt.get_cmap('viridis')
for j, k in enumerate(snap_keys):
    color = cmap(j / max(1, len(snap_keys) - 1))
    ax.plot(x_sorted, snapshots[k][order, 0],
            color=color, lw=1.6, label=f'step {k}')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Fit progression')
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)
fig1.tight_layout()

# 图 2：训练曲线 2x2
fig2, axes = plt.subplots(2, 2, figsize=(13, 9))

ax = axes[0, 0]
ax.plot(steps, losses, lw=1)
ax.set_xlabel('iter'); ax.set_ylabel('MSE loss')
ax.set_title('Loss (linear)')
ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(steps, np.maximum(losses, 1e-12), lw=1)
ax.set_yscale('log')
ax.set_xlabel('iter'); ax.set_ylabel('MSE loss (log)')
ax.set_title('Loss (log scale)')
ax.grid(alpha=0.3, which='both')

ax = axes[1, 0]
ax.plot(steps, np.maximum(gn1_hist, 1e-12), lw=1, label='l1 grad norm')
ax.plot(steps, np.maximum(gn2_hist, 1e-12), lw=1, label='l2 grad norm')
ax.set_yscale('log')
ax.set_xlabel('iter'); ax.set_ylabel('grad norm (log)')
ax.set_title('Gradient norms')
ax.legend()
ax.grid(alpha=0.3, which='both')

ax = axes[1, 1]
ax.plot(steps, np.log10(np.maximum(gn1_hist, 1e-12)), lw=1, label='l1')
ax.plot(steps, np.log10(np.maximum(gn2_hist, 1e-12)), lw=1, label='l2')
ax.set_xlabel('iter'); ax.set_ylabel('log10(grad norm)')
ax.set_title('Gradient norms (log10)')
ax.legend()
ax.grid(alpha=0.3)

fig2.tight_layout()

# 图 3：参数分布
fig3, axes = plt.subplots(2, 2, figsize=(12, 8))
items = [
    (axes[0, 0], l1.W, 'l1.W'),
    (axes[0, 1], l1.b, 'l1.b'),
    (axes[1, 0], l2.W, 'l2.W'),
    (axes[1, 1], l2.b, 'l2.b'),
]
for ax, p, name in items:
    if p is None or p.data is None:
        ax.set_title(f'{name}: None')
        continue
    ax.hist(p.data.ravel(), bins=20, edgecolor='black', alpha=0.8)
    ax.set_title(f'{name} (shape={p.data.shape})')
    ax.grid(alpha=0.3)
fig3.suptitle('Parameter distributions after training')
fig3.tight_layout()
plt.show()
