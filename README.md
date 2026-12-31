<div align="center">

# DeZero - Asakawa Version

**一个基于 NumPy 的轻量级深度学习框架，支持动态计算图、自动微分与可选的 GPU 加速。**<br />

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![NumPy 2.x](https://img.shields.io/badge/NumPy-2.x-013243.svg)](https://numpy.org/)
[![CuPy Optional](https://img.shields.io/badge/GPU-CuPy-orange.svg)](https://cupy.dev/)
[![dpnp Optional](https://img.shields.io/badge/GPU-dpnp-blue.svg)](https://intelpython.github.io/dpnp/)

<p>
  <a href="#quick-start"><strong>快速开始</strong></a> &nbsp;·&nbsp;
  <a href="#gpu"><strong>GPU 加速</strong></a> &nbsp;·&nbsp;
  <a href="#weights"><strong>权重保存</strong></a> &nbsp;·&nbsp;
  <a href="#tests"><strong>测试</strong></a>
</p>

</div>

> [!IMPORTANT]
> 本项目是在《深度学习入门 3》([deep-learning-from-scratch-3](https://github.com/oreilly-japan/deep-learning-from-scratch-3)) 学习的过程中逐步实现并扩展。仅用于学习与实验，不适用于生产环境。

---

<a id="preview"></a>
## 效果预览

<table>
  <tr>
    <td width="60%" align="center" valign="top">
      <a href="./spiral.png">
        <img src="./spiral.png" alt="Spiral 三分类" height="420" />
      </a>
      <br />
      <sub><strong>Spiral 三分类</strong></sub>
    </td>
    <td width="40%" align="center" valign="top">
      <a href="./graph.png">
        <img src="./graph.png" alt="由 DeZero 生成的动态计算图" height="420" />
      </a>
      <br />
      <sub><strong>计算图可视化</strong></sub>
    </td>
  </tr>
</table>

---

<a id="highlights"></a>
## 特性亮点

- **Define-by-run 自动微分** — `Variable`、`Parameter` 与 `Function` 在每次前向计算时动态构建计算图，支持反向传播、梯度累加和 `create_graph` 高阶求导。
- **CPU / GPU 自适应** — 默认使用 NumPy 与 CPU，无需任何额外配置；安装 CuPy（NVIDIA CUDA / AMD ROCm）或 Intel `dpnp` + `dpctl`（Intel Arc / SYCL GPU）后可按需将模型、变量与数据切换到 GPU。`Variable`、`Layer`、`DataLoader` 均提供 `to_gpu()` / `to_cpu()`，数值运算通过 `cuda.get_array_module` 自动选择 NumPy 或对应 GPU 数组后端。
- **统一的数据类型管理** — 默认 `float32`；标量常量、权重初始化、交叉熵 one-hot 等都会保持输入数组的 dtype。
- **紧凑而完整的训练栈** — 内置 `Linear`、`MLP`、`relu`、`sigmoid`、`tanh`、`dropout`、`softmax`、`log_softmax`、`mean_squared_error`、`softmax_cross_entropy`、`max/min/clip`、切片与广播等常用运算；通过 `Config.train` 与 `test_mode()` 切换训练/测试模式。
- **多种优化器** — `SGD`、`MomentumSGD`、`AdaGrad`、`RMSprop`、`AdaDelta`、`Adam`、`AdamW`，支持参数分组之外的 hook 机制（如梯度裁剪、权重衰减）。
- **数据加载与预处理** — 提供 `MNIST`、`Spiral` 数据集，`DataLoader` 支持打乱、分批以及 GPU 批次，`transforms` 提供 `Flatten`、`Normalize`、`ToFloat`、`ToArray`、`ToPIL` 等。
- **权重持久化** — 使用 `.npz` 保存/加载全部参数，支持压缩开关、`strict` 严格校验、形状校验和原子写入；默认保存到 `dezero/.tmp`，加载时保持模型当前所在设备。
- **计算图可视化** — 通过 Graphviz `dot` 生成前向/反向计算图，便于调试和理解自动微分。

---

<a id="quick-start"></a>
## 快速开始

### 环境要求

- Python 3.10+（当前在 Windows 11、Python 3.13 上测试）
- 必需依赖：`numpy`、`matplotlib`、`Pillow`、`tqdm`
- 可选依赖：`networkx`、`graphviz` 以及对应的 Graphviz `dot` 可执行文件；GPU 加速需要 CuPy（ROCm/CUDA）或 Intel `dpnp` + `dpctl`

### 安装

```powershell
git clone https://github.com/EightEggs/DeZero.git
cd DeZero
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

可选依赖与 GPU 后端的安装说明都写在 [requirements.txt](./requirements.txt) 中。

### 运行 MNIST 示例

```powershell
# CPU 训练 MNIST（step51）
.\.venv\Scripts\python.exe steps\step51.py

# GPU 训练 MNIST（step52）
.\.venv\Scripts\python.exe steps\step52.py

# 训练 MNIST 并演示权重保存与重新加载（step53）
.\.venv\Scripts\python.exe steps\step53.py
```

### 最小使用示例

```python
import numpy as np

from dezero import Adam, MLP, accuracy, relu, softmax_cross_entropy
from dezero.datasets import DataLoader, Spiral

np.random.seed(0)
train_set = Spiral(train=True)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)

model = MLP((16, 16, 3), activation=relu)
optimizer = Adam(0.01).setup(model)

for epoch in range(100):
    total_loss = total_acc = total_n = 0
    for x_batch, t_batch in train_loader:
        y = model(x_batch)
        loss = softmax_cross_entropy(y, t_batch)

        model.cleargrads()
        loss.backward()
        optimizer.update()

        total_loss += float(loss.data) * len(t_batch)
        total_acc += float(accuracy(y, t_batch)) * len(t_batch)
        total_n += len(t_batch)

    if (epoch + 1) % 10 == 0:
        print(
            f"epoch {epoch + 1}: "
            f"loss={total_loss / total_n:.4f}, "
            f"acc={total_acc / total_n:.4f}"
        )
```

---

<a id="gpu"></a>
## GPU 加速

框架默认在 CPU 上运行；只有显式调用 GPU 接口时才会使用 GPU：

```python
from dezero import MLP, relu, softmax_cross_entropy
from dezero.datasets import DataLoader, MNIST

model = MLP((1000, 100, 10), activation=relu).to_gpu()
train_loader = DataLoader(MNIST(train=True), batch_size=200, shuffle=True, gpu=True)

x_batch, t_batch = next(iter(train_loader))
y = model(x_batch)
loss = softmax_cross_entropy(y, t_batch)
loss.backward()
```

- `cuda.gpu_enable` 只表示已检测到可用 GPU 后端（可通过 `cuda.backend` 查看是 `"cupy"`、`"dpnp"` 还是 `None`，通过 `cuda.device_name()` 查看设备名），不会自动迁移数据；
- 可通过环境变量 `DEZERO_GPU_BACKEND` 控制后端选择：`auto`（默认，优先 CuPy，其次 `dpnp`）、`cupy`、`dpnp`、`none`/`cpu`；`auto` 在不可用时回退到 CPU，显式指定的后端不可用时会直接报错；
- 输入与模型参数需要位于同一设备，混用 NumPy 与 GPU `Variable` 会抛出明确的 `TypeError`；
- 使用完成后可通过 `model.to_cpu()`、`variable.to_cpu()`、`loader.to_cpu()` 或 `cuda.as_numpy(...)` 回到 CPU；
- GPU 后端需与硬件平台匹配：
  - **NVIDIA CUDA / AMD ROCm**：安装对应版本的 CuPy（本项目在 Windows + AMD RX 9070 XT（gfx1201）+ ROCm 10.2 预览环境下验证过 CuPy 路径）；
  - **Intel Arc / SYCL**：`pip install dpnp dpctl`（本项目在 Windows 11 + Intel Arc B580 + `dpnp 0.21.0` / `dpctl 0.23.0` Level Zero 环境下验证过完整测试集与 MNIST 训练）。只有存在真实 SYCL GPU 设备时 `gpu_enable` 才会置为 `True`。

---

<a id="weights"></a>
## 保存与加载权重

`Layer` 提供了 `save_weights(path, compress=True)` 与 `load_weights(path, strict=True)`：

```python
from dezero import MLP, relu

model = MLP((1000, 100, 10), activation=relu).to_gpu()
model(x_batch)  # 惰性参数需要先完成一次前向初始化

# 保存到 dezero/.tmp/mnist_mlp.npz
model.save_weights("mnist_mlp.npz")

# 新建同结构模型并加载
restored = MLP((1000, 100, 10), activation=relu).to_gpu()
restored.load_weights("mnist_mlp.npz", strict=True)
```

---

<a id="tests"></a>
## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test*.py" -v
```

- [tests/test.py](./tests/test.py)：CPU 单元测试，覆盖变量与反向传播、函数数值梯度校验、层与模型、优化器、数据加载、transforms、工具函数以及权重保存/加载；
- [tests/test_gpu.py](./tests/test_gpu.py)：GPU 测试，覆盖 CPU/GPU 数值一致性、`float32` dtype 保持、设备切换、GPU 权重保存/加载、GPU 后端 DataLoader 与 transforms，以及后端选择逻辑；
- 没有可用 GPU 后端时，GPU 测试类会自动跳过。

---

<a id="structure"></a>
## 项目结构

```text
DeZero/
├── dezero/                 # 框架核心
│   ├── __init__.py         # 对外导出
│   ├── core.py             # Variable、Parameter、Function、自动微分与基础函数
│   ├── core_simple.py      # 早期简化版核心（不建议使用）
│   ├── cuda.py             # NumPy / GPU（CuPy、dpnp）适配与设备转换
│   ├── layers.py           # Layer、Linear、参数管理与权重存取
│   ├── models.py           # Model、MLP
│   ├── optimizers.py       # SGD、MomentumSGD、AdaGrad、RMSprop、AdaDelta、Adam、AdamW
│   ├── datasets.py         # MNIST、Spiral、Dataset、DataLoader
│   ├── transforms.py       # 图像 / 数组预处理变换
│   └── utils.py            # 准确率、计算图可视化、下载与通用工具
├── steps/                  # 按 step01 ... step53 递进的示例脚本
├── tests/
│   ├── __init__.py
│   ├── test.py             # CPU 测试
│   └── test_gpu.py         # GPU 测试
├── requirements.txt        # 必需与可选依赖
├── graph.png               # 计算图可视化示例
├── spiral.png              # Spiral 三分类训练效果示例
└── LICENSE
```

---

## 说明与许可

- 仅用于学习、实验和教学，不保证 API 稳定性，也不建议用于生产环境；
- 项目遵循 MIT License，详见 [LICENSE](./LICENSE)。
