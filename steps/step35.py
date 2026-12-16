# tan and tanh functions
if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from dezero import Variable, Function
from dezero.utils import plot_dot_graph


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


if __name__ == "__main__":

    x = Variable(np.array(1), name="x")
    y = tanh(x)
    y.name = "y"
    y.backward(create_graph=True)


    iters = 5
    for i in range(iters):
        gx = x.grad
        x.cleargrad()
        gx.backward(create_graph=True)

    gx = x.grad
    gx.name = "gx" + str(iters + 1)
    plot_dot_graph(gx, verbose=False, filename=".tmp/tanh.png")
