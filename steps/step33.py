if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from dezero import Variable


def f(x: Variable) -> Variable:
    y = x**4 - 2 * x**2
    return y


if __name__ == "__main__":
    x = Variable(np.array(2.0))

    y = f(x)
    print(f"x = {x}, y = {y}")

    y.backward(create_graph=True)
    print(f"x.grad = {x.grad}")

    gx = x.grad
    x.cleargrad()
    gx.backward()
    print(f"x.grad = {x.grad}")

    print("\n=== 牛顿法优化 f(x) = x^4 - 2x^2 ===")

    x0 = Variable(np.array(2.0))
    for i in range(10):
        print(f"step = {i}, x0= {x0}")
        y0 = f(x0)

        y0.backward(create_graph=True)
        gx0 = x0.grad
        x0.cleargrad()

        gx0.backward(create_graph=True)
        gx1 = x0.grad
        x0.cleargrad()

        x0.data -= gx0.data / gx1.data

    print(f"Final: x0 = {x0}, f(x0) = {f(x0)}")
