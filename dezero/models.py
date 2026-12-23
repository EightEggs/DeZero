from typing import Callable

from dezero import Layer, utils, sigmoid
import dezero.layers as L


class Model(Layer):
    def __init__(self):
        super().__init__()

    def plot(self, *inputs, verbose=False, filename="model.png"):
        y = self.forward(*inputs)
        return utils.plot_dot_graph(y, verbose=verbose, filename=filename)


class MLP(Model):
    def __init__(self, fc_output_sizes, activation: Callable = sigmoid):
        super().__init__()
        fc_output_sizes = tuple(fc_output_sizes)
        if not fc_output_sizes:
            raise ValueError("fc_output_sizes must be non-empty")
        if not callable(activation):
            raise TypeError("activation must be callable")

        self.activation = activation
        self.layers = []

        for i, out_size in enumerate(fc_output_sizes):
            layer = L.Linear(out_size)
            setattr(self, f"l{i}", layer)
            self.layers.append(layer)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)
