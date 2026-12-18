if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from dezero import Variable, Function, utils


class Sum(Function):
    def __init__(self, axis=None, keepdims=False):
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, x):
        self.x_shape = x.shape
        y = x.sum(axis=self.axis, keepdims=self.keepdims)
        return y

    def backward(self, gy):
        if not self.keepdims:
            gy = utils.reshape_sum_backward(gy, self.x_shape, self.axis)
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
        gx = utils.sum_to(gy, self.x_shape)
        return gx

def broadcast_to(x, shape):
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
    return SumTo(shape)(x)

if __name__ == "__main__":
    x = Variable(np.random.rand(2, 3, 4))
    y = sum_to(x, (2, 1, 4))
    y.backward(retain_grad=True)
    print(f"x: {x}")
    print(f"x.grad: {x.grad}")
    print(f"y: {y}")
    print(f"y.grad: {y.grad}")

    print("\n=======BroadcastTo test=======\n")
    x0 = Variable(np.array([1,2,3]))
    x1 = Variable(np.array([10]))
    y = x0 + x1
    print(f"x0: {x0}")
    print(f"x1: {x1}")
    print(f"y: {y}")

    y.backward(retain_grad=True)
    print(f"x0.grad: {x0.grad}")
    print(f"x1.grad: {x1.grad}")
    print(f"y.grad: {y.grad}")
