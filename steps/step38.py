if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from dezero import Variable, Function
from dezero.core import as_variable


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


if __name__ == "__main__":
    x = Variable(np.array([[0, 1, 2], [3, 4, 5]]))
    y = _reshape(x, (6,))
    y.backward(retain_grad=True)
    print("y:", y)
    print("y.grad:", y.grad)
    print("x.grad:", x.grad)

    print("------------------")

    x = Variable(np.array([[0, 1, 2], [3, 4, 5]]))
    y = _transpose(x)
    y.backward(retain_grad=True)
    print("y:", y)
    print("y.grad:", y.grad)
    print("x.grad:", x.grad)
