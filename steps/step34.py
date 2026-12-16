# sin and cos functions
if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from dezero import Variable, Function

class Sin(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        y = np.sin(x)
        return y

    def backward(self, gy: Variable) -> Variable:
        x, = self.inputs
        gx = gy * cos(x)
        return gx

class Cos(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        y = np.cos(x)
        return y

    def backward(self, gy: Variable) -> Variable:
        x, = self.inputs
        gx = gy * -sin(x)
        return gx

def sin(x: Variable) -> Variable:
    return Sin()(x)

def cos(x: Variable) -> Variable:
    return Cos()(x)


if __name__ == "__main__":

    import matplotlib.pyplot as plt

    x = Variable(np.linspace(-2*np.pi, 2*np.pi, 200))
    y = sin(x)
    y.backward(create_graph=True)

    logs = [y.data]
    for i in range(3):
        gx = x.grad
        x.cleargrad()
        gx.backward(create_graph=True)
        logs.append(gx.data)

    labels = ["y=sin(x)", "y'", "y''", "y'''"]
    for i, log in enumerate(logs):
        plt.plot(x.data, log, label=labels[i])
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.show()
