import builtins
from contextlib import contextmanager, nullcontext
import heapq
import weakref
import numpy as np

from dezero import cuda, utils


class Config:
    enable_backprop = True
    train = True


@contextmanager
def using_config(name, value):
    old_value = getattr(Config, name)
    setattr(Config, name, value)
    try:
        yield
    finally:
        setattr(Config, name, old_value)


def no_grad():
    return using_config("enable_backprop", False)


def test_mode():
    return using_config("train", False)


class Variable:
    __array_priority__ = 200

    def __init__(self, data, name: str = None):
        if not isinstance(name, str) and name is not None:
            raise TypeError("`name` must be a string or None.")
        if data is not None and not isinstance(data, cuda.array_types):
            if np.isscalar(data) and not isinstance(data, (str, bytes)):
                data = np.array(data)
            else:
                raise TypeError(
                    "Invalid type for data: "
                    f"{type(data).__name__}. Expected a NumPy/GPU array, "
                    "a number, or None."
                )
        self.data = data
        self.name = name
        self.grad = None
        self.creator = None
        self.generation = 0

    def __repr__(self):
        p = str(self.data).replace("\n", "\n" + " " * 9)
        return f"Variable({p})"

    def __len__(self):
        return len(self.data)

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def T(self):
        return self.transpose()

    def max(self, axis=None, keepdims=False):
        return max(self, axis, keepdims)

    def min(self, axis=None, keepdims=False):
        return min(self, axis, keepdims)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        return _reshape(self, shape)

    def transpose(self, axes=None):
        return _transpose(self, axes)

    def sum(self, axis=None, keepdims=False):
        return sum(self, axis=axis, keepdims=keepdims)

    def sum_to(self, shape):
        return sum_to(self, shape)

    def broadcast_to(self, shape):
        return broadcast_to(self, shape)

    def astype(self, dtype):
        return Variable(self.data.astype(dtype))

    def to_cpu(self):
        """Move ``self.data`` to host memory (NumPy)."""
        if self.data is not None:
            self.data = cuda.as_numpy(self.data)
        return self

    def to_gpu(self):
        """Move ``self.data`` to GPU memory (active GPU backend)."""
        if self.data is not None:
            self.data = cuda.as_gpu(self.data)
        return self

    def set_creator(self, func: "Function"):
        self.creator = func
        self.generation = func.generation + 1

    def backward(self, retain_grad=False, create_graph=False):
        if not Config.enable_backprop:
            raise RuntimeError("backprop is disabled by `no_grad()`.")

        if self.data is None:
            raise RuntimeError("cannot backward: `self.data` is None.")

        if self.creator is None:
            raise RuntimeError(
                "cannot backward: this Variable has no creator. "
                "If you want higher-order gradients, call the first backward "
                "with create_graph=True."
            )

        if self.grad is None:
            xp = cuda.get_array_module(self.data)
            self.grad = Variable(xp.ones_like(self.data))

        funcs = []
        seen_set = set()

        def add_func(f):
            if f not in seen_set:
                seen_set.add(f)
                # 用负号使堆按generation从大到小排序
                heapq.heappush(funcs, (-f.generation, f))

        add_func(self.creator)

        while funcs:
            f = heapq.heappop(funcs)[1]
            gys = [output().grad for output in f.outputs]

            with no_grad() if not create_graph else nullcontext():
                gxs = f.backward(*gys)
                if not isinstance(gxs, tuple):
                    gxs = (gxs,)
                for x, gx in zip(f.inputs, gxs):
                    if x.grad is None:
                        x.grad = gx
                    else:
                        x.grad = x.grad + gx  # use Variable.__add__
                    if x.creator is not None:
                        add_func(x.creator)

            if not retain_grad:
                for output in f.outputs:
                    output().grad = None

    def cleargrad(self):
        self.grad = None


def as_array(x, array_module=np) -> np.ndarray:
    if isinstance(x, Variable):
        return x.data
    if np.isscalar(x):
        return array_module.array(x)
    return x


def as_variable(x) -> Variable:
    if isinstance(x, Variable):
        return x
    return Variable(x)


def _as_operand(x, like):
    """Prepare a non-Variable operand for an operation involving ``like``.

    Scalars and plain arrays are converted to the module of the other operand
    so that e.g. ``cupy_variable + 1`` works without surprising the user.
    Variables with data on a different module raise a clear error instead of
    silently copying gradients across devices.
    """
    xp = cuda.get_array_module(like)
    if isinstance(x, Variable):
        if x.data is not None and not cuda.same_device(x.data, like):
            raise TypeError(
                "Cannot mix Variables on different devices/queues in one operation. "
                "Move them to the same device first with `to_cpu()` or "
                "`to_gpu()`."
            )
        return x
    if x is None:
        return None
    if np.isscalar(x):
        dtype = getattr(like, "dtype", None)
        # Keep Python scalar constants in the dtype of the other operand, e.g.
        # float32_array * 0.5 stays float32 instead of being promoted to float64.
        if dtype is not None and (
            np.issubdtype(dtype, np.floating)
            or (
                np.issubdtype(dtype, np.integer)
                and isinstance(x, (int, bool, np.integer))
            )
        ):
            if xp is np:
                return xp.asarray(x, dtype=dtype)
            return cuda.as_gpu(x, dtype=dtype, like=like)
        return xp.array(x) if xp is np else cuda.as_gpu(x, like=like)
    if isinstance(x, np.ndarray):
        return x if xp is np else cuda.as_gpu(x, like=like)
    if cuda.is_gpu_array(x):
        return x if xp is not np else cuda.as_numpy(x)
    return x


class Parameter(Variable):
    pass


class Function:
    def __init__(self):
        self.inputs = None
        self.outputs = None
        self.generation = 0

    def __lt__(self, other: "Function"):
        return self.generation < other.generation

    def __call__(self, *inputs: Variable) -> list[Variable] | Variable:
        inputs = [as_variable(x) for x in inputs]
        xs = [x.data for x in inputs]

        non_none = [x for x in xs if x is not None]
        if non_none and any(not cuda.same_device(x, non_none[0]) for x in non_none[1:]):
            raise TypeError(
                "Cannot mix arrays on different devices/queues in one operation. "
                "Move all inputs to the same device first."
            )

        ys = self.forward(*xs)
        if not isinstance(ys, tuple):
            ys = (ys,)
        outputs = [Variable(y) for y in ys]

        if Config.enable_backprop:
            self.generation = builtins.max(x.generation for x in inputs)
            for output in outputs:
                output.set_creator(self)

        self.inputs = inputs
        self.outputs = [weakref.ref(output) for output in outputs]
        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, *_xs: np.ndarray):
        raise NotImplementedError()

    def backward(self, *gys: np.ndarray):
        raise NotImplementedError()


class Reshape(Function):
    def __init__(self, shape):
        self.shape = shape

    def forward(self, x):
        self.x_shape = x.shape
        y = x.reshape(self.shape)
        return y

    def backward(self, gy):
        return gy.reshape(self.x_shape)


def _reshape(x, shape):
    if x.shape == shape:
        return as_variable(x)
    return Reshape(shape)(x)


class Transpose(Function):
    def __init__(self, axes=None):
        self.axes = axes

    def forward(self, x):
        y = x.transpose(self.axes)
        return y

    def backward(self, gy):
        if self.axes is None:
            return gy.transpose()
        axes_len = len(self.axes)
        inv_axes = tuple(np.argsort(np.array(self.axes) % axes_len))
        return gy.transpose(inv_axes)


def _transpose(x, axes=None):
    if axes is None and x.ndim <= 1:
        return as_variable(x)
    if axes is not None and len(axes) != x.ndim:
        raise ValueError(
            f"axes length must be equal to x.ndim. "
            f"x.ndim: {x.ndim}, axes length: {len(axes)}"
        )
    return Transpose(axes)(x)


class Sum(Function):
    def __init__(self, axis=None, keepdims=False):
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, x):
        self.x_shape = x.shape
        y = x.sum(axis=self.axis, keepdims=self.keepdims)
        return y

    def backward(self, gy):
        gy = utils.reshape_sum_backward(gy, self.x_shape, self.axis, self.keepdims)
        gx = broadcast_to(gy, self.x_shape)
        return gx


def sum(x, axis=None, keepdims=False):
    return Sum(axis=axis, keepdims=keepdims)(x)


class BroadcastTo(Function):
    def __init__(self, shape):
        self.shape = shape

    def forward(self, x):
        self.x_shape = x.shape
        xp = cuda.get_array_module(x)
        y = xp.broadcast_to(x, self.shape)
        return y

    def backward(self, gy):
        gx = sum_to(gy, self.x_shape)
        return gx


def broadcast_to(x, shape):
    if x.shape == shape:
        return as_variable(x)
    return BroadcastTo(shape)(x)


class SumTo(Function):
    def __init__(self, shape):
        self.shape = shape

    def forward(self, x):
        self.x_shape = x.shape
        y = utils.sum_to(x, self.shape)
        return y

    def backward(self, gy):
        gx = broadcast_to(gy, self.x_shape)
        return gx


def sum_to(x, shape):
    if x.shape == shape:
        return as_variable(x)
    return SumTo(shape)(x)


class MatMul(Function):
    def forward(self, x, W):
        y = x.dot(W)
        return y

    def backward(self, gy):
        x, W = self.inputs
        gx = matmul(gy, W.T)
        gW = matmul(x.T, gy)
        return gx, gW


def matmul(x, W):
    return MatMul()(x, W)


class Add(Function):
    def forward(self, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
        self.x0_shape = x0.shape
        self.x1_shape = x1.shape
        y = x0 + x1
        return y

    def backward(self, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx0, gx1 = gy, gy
        if self.x0_shape != self.x1_shape:
            gx0 = sum_to(gx0, self.x0_shape)
            gx1 = sum_to(gx1, self.x1_shape)
        return (gx0, gx1)


def add(x0: Variable, x1: Variable):
    x0 = as_variable(x0)
    x1 = _as_operand(x1, x0)
    return Add()(x0, x1)


class Neg(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return -x

    def backward(self, gy: np.ndarray) -> np.ndarray:
        return -gy


def neg(x: Variable):
    return Neg()(x)


class Sub(Function):
    def forward(self, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
        self.x0_shape = x0.shape
        self.x1_shape = x1.shape
        y = x0 - x1
        return y

    def backward(self, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx0, gx1 = gy, -gy
        if self.x0_shape != self.x1_shape:
            gx0 = sum_to(gx0, self.x0_shape)
            gx1 = sum_to(gx1, self.x1_shape)
        return (gx0, gx1)


def sub(x0: Variable, x1: Variable):
    x0 = as_variable(x0)
    x1 = _as_operand(x1, x0)
    return Sub()(x0, x1)


def rsub(x0: Variable, x1: Variable):
    x0 = as_variable(x0)
    x1 = _as_operand(x1, x0)
    return Sub()(x1, x0)


class Mul(Function):
    def forward(self, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
        self.x0_shape = x0.shape
        self.x1_shape = x1.shape
        y = x0 * x1
        return y

    def backward(self, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0, x1 = self.inputs
        gx0 = gy * x1
        gx1 = gy * x0
        if self.x0_shape != gy.shape:
            gx0 = sum_to(gx0, self.x0_shape)
        if self.x1_shape != gy.shape:
            gx1 = sum_to(gx1, self.x1_shape)
        return gx0, gx1


def mul(x0: Variable, x1: Variable):
    x0 = as_variable(x0)
    x1 = _as_operand(x1, x0)
    return Mul()(x0, x1)


class Div(Function):
    def forward(self, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
        self.x0_shape = x0.shape
        self.x1_shape = x1.shape
        y = x0 / x1
        return y

    def backward(self, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0, x1 = self.inputs
        gx0 = gy / x1
        gx1 = -gy * x0 / (x1**2)
        if self.x0_shape != gy.shape:
            gx0 = sum_to(gx0, self.x0_shape)
        if self.x1_shape != gy.shape:
            gx1 = sum_to(gx1, self.x1_shape)
        return gx0, gx1


def div(x0: Variable, x1: Variable):
    x0 = as_variable(x0)
    x1 = _as_operand(x1, x0)
    return Div()(x0, x1)


def rdiv(x0: Variable, x1: Variable):
    x0 = as_variable(x0)
    x1 = _as_operand(x1, x0)
    return Div()(x1, x0)


class Exp(Function):
    def forward(self, x):
        xp = cuda.get_array_module(x)
        y = xp.exp(x)
        return y

    def backward(self, gy):
        y = self.outputs[0]()
        gx = gy * y
        return gx


def exp(x):
    return Exp()(x)


class Log(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        xp = cuda.get_array_module(x)
        return xp.log(x)

    def backward(self, gy):
        x = self.inputs[0]
        return gy / x


def log(x: Variable) -> Variable:
    x = as_variable(x)
    return Log()(x)


class Pow(Function):
    def forward(self, x0, x1):
        self.x0_shape = x0.shape
        self.x1_shape = x1.shape
        xp = cuda.get_array_module(x0)
        return xp.power(x0, x1)

    def backward(self, gy):
        x0, x1 = self.inputs

        gx0 = gy * x1 * (x0 ** (x1 - 1))
        gx1 = gy * log(x0) * (x0**x1)

        if gx0.shape != self.x0_shape:
            gx0 = sum_to(gx0, x0.shape)
        if gx1.shape != self.x1_shape:
            gx1 = sum_to(gx1, x1.shape)
        return gx0, gx1


def pow(x0: Variable, x1: Variable):
    x0 = as_variable(x0)
    x1 = _as_operand(x1, x0)
    return Pow()(x0, x1)


def rpow(x0: Variable, x1: Variable):
    x0 = as_variable(x0)
    x1 = _as_operand(x1, x0)
    return Pow()(x1, x0)


class Sin(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        xp = cuda.get_array_module(x)
        y = xp.sin(x)
        return y

    def backward(self, gy: Variable) -> Variable:
        (x,) = self.inputs
        gx = gy * cos(x)
        return gx


class Cos(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        xp = cuda.get_array_module(x)
        y = xp.cos(x)
        return y

    def backward(self, gy: Variable) -> Variable:
        (x,) = self.inputs
        gx = gy * -sin(x)
        return gx


def sin(x: Variable) -> Variable:
    return Sin()(x)


def cos(x: Variable) -> Variable:
    return Cos()(x)


class Tan(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        xp = cuda.get_array_module(x)
        y = xp.tan(x)
        return y

    def backward(self, gy: Variable) -> Variable:
        y = self.outputs[0]()
        gx = gy * (1 + y * y)
        return gx


class Tanh(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        xp = cuda.get_array_module(x)
        y = xp.tanh(x)
        return y

    def backward(self, gy: Variable) -> Variable:
        y = self.outputs[0]()
        gx = gy * (1 - y * y)
        return gx


def tan(x: Variable) -> Variable:
    return Tan()(x)


def tanh(x: Variable) -> Variable:
    return Tanh()(x)


class Linear(Function):
    def forward(self, x, W, b):
        y = x.dot(W)
        if b is not None:
            y += b
        return y

    def backward(self, gy):
        x, W, b = self.inputs
        gb = None if b.data is None else sum_to(gy, b.shape)
        gx = matmul(gy, W.T)
        gW = matmul(x.T, gy)
        return gx, gW, gb


def linear(x, W, b=None):
    return Linear()(x, W, b)


class Sigmoid(Function):
    def forward(self, x):
        # y = 1 / (1 + exp(-x))
        xp = cuda.get_array_module(x)
        y = xp.tanh(x * 0.5) * 0.5 + 0.5  # Better implementation
        return y

    def backward(self, gy):
        y = self.outputs[0]()
        gx = gy * y * (1 - y)
        return gx


def sigmoid(x):
    return Sigmoid()(x)


class ReLU(Function):
    def forward(self, x):
        xp = cuda.get_array_module(x)
        return xp.maximum(x, 0)

    def backward(self, gy):
        x = self.inputs[0]
        mask = x.data > 0
        # Return a Variable (not a raw array) so higher-order graphs stay valid.
        return gy * mask


def relu(x):
    return ReLU()(x)


def _validate_dropout_ratio(dropout_ratio):
    if not 0.0 <= dropout_ratio < 1.0:
        raise ValueError(
            f"dropout_ratio must be in [0, 1), got {dropout_ratio!r}."
        )


class Dropout(Function):
    """Inverted dropout: scales kept values by 1 / (1 - dropout_ratio)."""

    def __init__(self, dropout_ratio=0.5):
        super().__init__()
        _validate_dropout_ratio(dropout_ratio)
        self.dropout_ratio = dropout_ratio
        self.mask = None

    def forward(self, x):
        mask = cuda.rand(*x.shape, like=x) > self.dropout_ratio
        self.mask = mask
        scale = 1.0 / (1.0 - self.dropout_ratio)
        y = x * mask
        return (y * scale).astype(x.dtype)

    def backward(self, gy):
        scale = 1.0 / (1.0 - self.dropout_ratio)
        return gy * self.mask * scale


def dropout(x, dropout_ratio=0.5):
    _validate_dropout_ratio(dropout_ratio)
    x = as_variable(x)
    if not Config.train:
        return x
    return Dropout(dropout_ratio)(x)


class MeanSquaredError(Function):
    def forward(self, x0, x1):
        diff = x0 - x1
        y = (diff**2).sum() / len(diff)
        return y

    def backward(self, gy):
        x0, x1 = self.inputs
        diff = x0 - x1
        gx0 = gy * diff * (2.0 / len(diff))
        gx1 = -gx0
        return gx0, gx1


def mean_squared_error(x0, x1):
    x0 = as_variable(x0)
    x1 = _as_operand(x1, x0)
    return MeanSquaredError()(x0, x1)


class Softmax(Function):
    def __init__(self, axis=1):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        xp = cuda.get_array_module(x)
        m = x.max(axis=self.axis, keepdims=True)
        y = x - m
        y = xp.exp(y)
        y /= y.sum(axis=self.axis, keepdims=True)
        return y

    def backward(self, gy):
        y = self.outputs[0]()
        gx = y * gy
        sumdx = gx.sum(axis=self.axis, keepdims=True)
        return gx - y * sumdx


def softmax(x, axis=-1):
    return Softmax(axis)(x)


class LogSoftmax(Function):
    def __init__(self, axis=1):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        xp = cuda.get_array_module(x)
        m = x.max(axis=self.axis, keepdims=True)
        shifted = x - m
        log_z = xp.log(xp.exp(shifted).sum(axis=self.axis, keepdims=True))
        return shifted - log_z

    def backward(self, gy):
        y = self.outputs[0]()
        return gy - exp(y) * gy.sum(axis=self.axis, keepdims=True)


def log_softmax(x, axis=-1):
    return LogSoftmax(axis)(x)


class SoftmaxCrossEntropy(Function):
    def __init__(self, axis=1):
        super().__init__()
        self.axis = axis

    def forward(self, x, t):
        xp = cuda.get_array_module(x)
        N = x.shape[0]
        m = x.max(axis=self.axis, keepdims=True)
        shifted = x - m
        log_z = xp.log(xp.exp(shifted).sum(axis=self.axis, keepdims=True))
        log_p = shifted - log_z
        t_data = t.ravel()
        log_p = log_p[cuda.arange(N, like=x), t_data]
        return -log_p.sum() / N

    def backward(self, gy):
        x, t = self.inputs
        xp = cuda.get_array_module(x.data)
        N, CLS_NUM = x.shape
        gy_data = gy.data / N

        x_data = x.data
        m = x_data.max(axis=self.axis, keepdims=True)
        shifted = x_data - m
        exp_x = xp.exp(shifted)
        y_data = exp_x / exp_x.sum(axis=self.axis, keepdims=True)

        t_data = t.data.ravel()
        # Use the logits' dtype (not the label dtype) to avoid promoting a
        # float32 backward pass to float64 when labels are int64.
        t_onehot = cuda.eye(CLS_NUM, dtype=y_data.dtype, like=y_data)[t_data]
        gx = (y_data - t_onehot) * gy_data
        return as_variable(gx)


def softmax_cross_entropy(x, t, axis=-1):
    x = as_variable(x)
    t = _as_operand(t, x)
    return SoftmaxCrossEntropy(axis)(x, t)


class Max(Function):
    def __init__(self, axis=None, keepdims=False):
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, x):
        return x.max(axis=self.axis, keepdims=self.keepdims)

    def backward(self, gy):
        x = self.inputs[0]
        y = self.outputs[0]().data
        xp = cuda.get_array_module(x.data)

        shape = tuple(utils.max_backward_shape(x, self.axis))
        gy_data = gy.data.reshape(shape)
        y_data = y.reshape(shape)

        cond = x.data == y_data
        gy_b = xp.broadcast_to(gy_data, cond.shape)

        count = cond.sum(axis=self.axis, keepdims=True)
        count = xp.maximum(count, 1)  # 防 NaN 输入导致 0 除
        gx = gy_b * (cond / count)
        return as_variable(gx)


class Min(Max):
    def forward(self, x):
        return x.min(axis=self.axis, keepdims=self.keepdims)


def max(x, axis=None, keepdims=False):
    return Max(axis, keepdims)(x)


def min(x, axis=None, keepdims=False):
    return Min(axis, keepdims)(x)


class Clip(Function):
    def __init__(self, x_min, x_max):
        super().__init__()
        self.x_min = x_min
        self.x_max = x_max

    def forward(self, x):
        xp = cuda.get_array_module(x)
        return xp.clip(x, self.x_min, self.x_max)

    def backward(self, gy):
        x = self.inputs[0]
        x_data = x.data
        xp = cuda.get_array_module(x_data)

        mask = xp.ones_like(x_data, dtype=bool)
        if self.x_min is not None:
            mask &= x_data >= self.x_min
        if self.x_max is not None:
            mask &= x_data <= self.x_max

        # x_min >= x_max 时 np.clip 输出常数，梯度应为 0
        if (
            self.x_min is not None
            and self.x_max is not None
            and np.isscalar(self.x_min)
            and np.isscalar(self.x_max)
            and self.x_min >= self.x_max
        ):
            mask = xp.zeros_like(x_data, dtype=bool)

        gx = gy.data * mask
        return as_variable(gx)


def clip(x, x_min, x_max):
    return Clip(x_min, x_max)(x)


def _is_basic_indexing(slices) -> bool:
    if slices is Ellipsis or slices is None:
        return True
    if isinstance(slices, slice):
        return True
    if isinstance(slices, bool):
        return False
    if isinstance(slices, (int, np.integer)):
        return True
    if isinstance(slices, tuple):
        return all(_is_basic_indexing(s) for s in slices)
    return False


class GetItem(Function):
    def __init__(self, slices):
        super().__init__()
        self.slices = slices.copy() if isinstance(slices, list) else slices

    def forward(self, x):
        return x[self.slices]

    def backward(self, gy):
        x = self.inputs[0]
        f = GetItemGrad(self.slices, x.shape)
        return f(gy)


class GetItemGrad(Function):
    def __init__(self, slices, in_shape):
        super().__init__()
        self.slices = slices
        self.in_shape = in_shape

    def forward(self, gy):
        gx = cuda.zeros(self.in_shape, dtype=gy.dtype, like=gy)
        if _is_basic_indexing(self.slices):
            gx[self.slices] = gy
        else:
            cuda.scatter_add(gx, self.slices, gy)
        return gx

    def backward(self, ggx):
        return get_item(ggx, self.slices)


def get_item(x, slices):
    return GetItem(slices)(x)


################ SETUP ################


_setup_done = False


def setup_variable():
    global _setup_done
    if _setup_done:
        return

    Variable.__add__ = add
    Variable.__radd__ = add
    Variable.__mul__ = mul
    Variable.__rmul__ = mul
    Variable.__sub__ = sub
    Variable.__rsub__ = rsub
    Variable.__neg__ = neg
    Variable.__pow__ = pow
    Variable.__rpow__ = rpow
    Variable.__truediv__ = div
    Variable.__rtruediv__ = rdiv
    Variable.__getitem__ = get_item

    _setup_done = True


################ SETUP ################
