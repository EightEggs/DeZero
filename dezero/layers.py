import numpy as np
import weakref
from collections import OrderedDict

from dezero import cuda
from dezero.core import Parameter, linear


class Layer:
    def __init__(self):
        object.__setattr__(self, "_params", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())

    def __setattr__(self, name, value):
        params = self.__dict__.get("_params")
        modules = self.__dict__.get("_modules")
        if params is not None:
            params.pop(name, None)
        if modules is not None:
            modules.pop(name, None)
        self.__dict__.pop(name, None)

        if isinstance(value, Parameter):
            params[name] = value
            return
        if isinstance(value, Layer):
            modules[name] = value
            return
        super().__setattr__(name, value)

    def __delattr__(self, name):
        params = self.__dict__.get("_params")
        modules = self.__dict__.get("_modules")
        if params is not None and name in params:
            del params[name]
            return
        if modules is not None and name in modules:
            del modules[name]
            return
        super().__delattr__(name)

    def __getattr__(self, name):
        params = self.__dict__.get("_params")
        if params is not None and name in params:
            return params[name]

        modules = self.__dict__.get("_modules")
        if modules is not None and name in modules:
            return modules[name]

        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def __call__(self, *inputs):
        outputs = self.forward(*inputs)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        self.inputs = [weakref.ref(x) for x in inputs]
        self.outputs = [weakref.ref(y) for y in outputs]
        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, *inputs):
        raise NotImplementedError()

    def params(self, recurse=True):
        for param in self.__dict__.get("_params").values():
            yield param
        if recurse:
            for module in self.__dict__.get("_modules").values():
                yield from module.params(recurse=True)

    def cleargrads(self):
        for param in self.params():
            param.cleargrad()

    def to_cpu(self):
        """Move all parameters to host memory (NumPy)."""
        for param in self.params():
            param.to_cpu()
        return self

    def to_gpu(self):
        """Move all parameters to GPU memory (CuPy)."""
        for param in self.params():
            param.to_gpu()
        return self


class Linear(Layer):
    def __init__(self, out_size, nobias=False, dtype=np.float32, in_size=None):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size
        self.dtype = dtype

        self.W = Parameter(None, name="W")
        if self.in_size is not None:
            self._initW()

        if nobias:
            self.b = None
        else:
            self.b = Parameter(np.zeros(out_size, dtype), name="b")

    def _initW(self, xp=np):
        I, O = self.in_size, self.out_size
        if I is None or I <= 0:
            raise ValueError("in_size must be a positive integer")
        W_data = (xp.random.randn(I, O) * xp.sqrt(1 / I)).astype(self.dtype)
        self.W.data = W_data
        self.W.cleargrad()
        # ``b`` is created on CPU in __init__; if the weights are lazily
        # initialized on GPU, keep bias on the same device.
        if self.b is not None and self.b.data is not None:
            if cuda.get_array_module(self.b.data) is not xp:
                self.b.data = xp.asarray(self.b.data)
                self.b.cleargrad()

    def forward(self, x):
        if self.W.data is None:
            self.in_size = x.shape[-1]
            xp = cuda.get_array_module(x)
            self._initW(xp)

        y = linear(x, self.W, self.b)
        return y
