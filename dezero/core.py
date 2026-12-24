from contextlib import contextmanager, nullcontext
import heapq
from types import NoneType
import weakref
import numpy as np

from dezero import utils


class Config:
    enable_backprop = True

    @staticmethod
    @contextmanager
    def no_backprop():
        old = Config.enable_backprop
        Config.enable_backprop = False
        try:
            yield
        finally:
            Config.enable_backprop = old


class Variable:
    __array_priority__ = 200

    def __init__(self, data, name: str = None):
        if not isinstance(name, str) and name is not None:
            raise TypeError("`name` must be a string or None.")
        if type(data) in (int, float, None, np.int32, np.int64, np.float32, np.float64):
            data = np.array(data)
        if not isinstance(data, (np.ndarray, NoneType)):
            raise TypeError(f"Invalid type for data: {type(data).__name__}. ")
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

    def set_creator(self, func: "Function"):
        self.creator = func
        self.generation = func.generation + 1

    def backward(self, retain_grad=False, create_graph=False):
        if not Config.enable_backprop:
            raise RuntimeError("backprop is disabled by `Config.no_backprop()`.")

        if self.creator is None:
            raise RuntimeError(
                "cannot backward: this Variable has no creator. "
                "If you want higher-order gradients, call the first backward "
                "with create_graph=True."
            )

        if self.grad is None:
            self.grad = Variable(np.ones_like(self.data))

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

            with Config.no_backprop() if not create_graph else nullcontext():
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


def as_array(x) -> np.ndarray:
    if isinstance(x, Variable):
        return x.data
    if np.isscalar(x):
        return np.array(x)
    return x


def as_variable(x) -> Variable:
    if isinstance(x, Variable):
        return x
    return Variable(x)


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
        ys = self.forward(*xs)
        if not isinstance(ys, tuple):
            ys = (ys,)
        outputs = [Variable(y) for y in ys]

        if Config.enable_backprop:
            self.generation = max(x.generation for x in inputs)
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
        y = np.broadcast_to(x, self.shape)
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
    x1 = as_variable(x1)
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
    x1 = as_variable(x1)
    return Sub()(x0, x1)


def rsub(x0: Variable, x1: Variable):
    x1 = as_variable(x1)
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
    x1 = as_variable(x1)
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
    x1 = as_variable(x1)
    return Div()(x0, x1)


def rdiv(x0: Variable, x1: Variable):
    x1 = as_variable(x1)
    return Div()(x1, x0)


class Log(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.log(x)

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
        return np.power(x0, x1)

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
    x1 = as_variable(x1)
    return Pow()(x0, x1)


def rpow(x0: Variable, x1: Variable):
    x1 = as_variable(x1)
    return Pow()(x1, x0)


class Sin(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        y = np.sin(x)
        return y

    def backward(self, gy: Variable) -> Variable:
        (x,) = self.inputs
        gx = gy * cos(x)
        return gx


class Cos(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        y = np.cos(x)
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
        y = np.tan(x)
        return y

    def backward(self, gy: Variable) -> Variable:
        y = self.outputs[0]()
        gx = gy * (1 + y * y)
        return gx


class Tanh(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        y = np.tanh(x)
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
        y = np.tanh(x * 0.5) * 0.5 + 0.5  # Better implementation
        return y

    def backward(self, gy):
        y = self.outputs[0]()
        gx = gy * y * (1 - y)
        return gx


def sigmoid(x):
    return Sigmoid()(x)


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
    return MeanSquaredError()(x0, x1)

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

    _setup_done = True
