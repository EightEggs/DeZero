if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import numpy as np
from dezero import test_mode, dropout

x = np.ones(5)
print(x)

# training
y = dropout(x)
print(y)

# testing (predicting)
with test_mode():
    y = dropout(x)
    print(y)
