if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from dezero import Variable


def f(x: Variable) -> Variable:
    y = x**4 - 2 * x**2
    return y


def gx2(x: Variable) -> Variable:
    y = 12 * x**2 - 4
    return y


if __name__ == "__main__":
    x = Variable(np.array(2.0))

    for i in range(10):

        y = f(x)
        print(f"step {i}: x = {x.data}, y = {y.data}, gx2 = {gx2(x).data}")

        x.cleargrad()
        y.backward()

        x.data -= x.grad / gx2(x).data
