if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from dezero import Variable


def rosenbrock(x0, x1) -> Variable:
    y = 100 * (x1 - x0**2) ** 2 + (1 - x0) ** 2
    return y


if __name__ == "__main__":
    x0 = Variable(np.array(0.0))
    x1 = Variable(np.array(2.0))
    y = rosenbrock(x0, x1)

    y.backward()
    print(y)
    print(x0.grad)
    print(x1.grad)

    lr = 0.001
    for i in range(50000):
        x0.cleargrad()
        x1.cleargrad()
        y = rosenbrock(x0, x1)
        y.backward()

        x0.data -= lr * x0.grad
        x1.data -= lr * x1.grad

        if i % 1000 == 0:
            print(f"step {i}: x0 = {x0.data}, x1 = {x1.data}, y = {y.data}")