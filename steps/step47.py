if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from dezero import Variable, softmax, softmax_cross_entropy
from dezero.models import MLP

x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
y = x[:, 2]
print(y)

y.backward()
print(x.grad)
print()

model = MLP((10, 3))
y1 = model(x)
p1 = softmax(y)
print(y1)
print(p1)
print()

t = np.array([0, 1])
y2 = model(x)
loss = softmax_cross_entropy(y2, t)
print(loss)
print()
