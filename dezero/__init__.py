from dezero import cuda

is_simple_core = False

if is_simple_core:
    from dezero.core_simple import Config
    from dezero.core_simple import Variable
    from dezero.core_simple import Function
    from dezero.core_simple import as_array
    from dezero.core_simple import as_variable
    from dezero.core_simple import setup_variable

else:
    from dezero.core import Config
    from dezero.core import Variable, Parameter, Function
    from dezero.core import as_array, as_variable, get_item
    from dezero.core import using_config, test_mode, no_grad
    from dezero.core import sum, sum_to, broadcast_to, matmul
    from dezero.core import sin, cos, tan, tanh, linear, sigmoid, relu
    from dezero.core import dropout
    from dezero.core import mean_squared_error, log_softmax, softmax, softmax_cross_entropy
    from dezero.core import setup_variable

    from dezero.layers import Layer, Linear
    from dezero.models import Model, MLP
    from dezero.optimizers import (
        Optimizer,
        SGD,
        MomentumSGD,
        AdaGrad,
        RMSprop,
        AdaDelta,
        Adam,
        AdamW,
    )
    from dezero.datasets import Dataset, DataLoader

from dezero.utils import plot_dot_graph, accuracy

setup_variable()
__version__ = "0.0.2"
