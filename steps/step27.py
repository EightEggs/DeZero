if "__file__" in globals():
    import os, sys
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import math
import numpy as np
from dezero import Variable, Function, plot_dot_graph

class Sin(Function):
    def forward(self, x: np.ndarray) -> np.ndarray:
        y = np.sin(x)
        return y

    def backward(self, gy: Variable) -> Variable:
        x = self.inputs[0].data
        gx = gy * np.cos(x)
        return gx

def sin(x: Variable) -> Variable:
    return Sin()(x)

def my_sin(x: Variable, threshold: float = 1e-6) -> Variable:
    y = 0
    for i in range(1000000):
        c = (-1) ** i / math.factorial(2 * i + 1)
        term = c * x ** (2 * i + 1)
        y += term
        if np.abs(term.data) < threshold:
            break
    return y

if __name__ == "__main__":
    x = Variable(np.array(np.pi / 4))
    y = sin(x)
    y.backward()
    print(y.data)
    print(x.grad)

    x2 = Variable(np.array(np.pi / 4))
    x2.name = "x"
    y2 = my_sin(x2, threshold=1e-32)
    y2.name = "y"
    y2.backward()
    print(y2.data)
    print(x2.grad)

    plot_dot_graph(y2, verbose=False, filename=".tmp/my_sin.png")
