import math
import os
import tempfile
from pathlib import Path

import numpy as np
import weakref
from collections import OrderedDict

from dezero import cuda
from dezero.core import Parameter, linear
from dezero.utils import CACHE_DIR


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
        """Move all parameters to GPU memory (active GPU backend)."""
        for param in self.params():
            param.to_gpu()
        return self

    def _flatten_params(self, params_dict, parent_key=""):
        prefix = parent_key + "/" if parent_key else ""

        for name, param in self.__dict__.get("_params", {}).items():
            params_dict[prefix + name] = param

        for name, module in self.__dict__.get("_modules", {}).items():
            module._flatten_params(params_dict, prefix + name)

    @staticmethod
    def _resolve_weights_path(path):
        """Bare file names are placed in ``dezero/.tmp``."""
        path = Path(path)
        if not path.is_absolute() and path.parent == Path("."):
            path = CACHE_DIR / path.name
        if path.suffix.lower() != ".npz":
            path = path.with_name(path.name + ".npz")
        return path

    def save_weights(self, path="model.npz", compress=True):
        """Save parameters to an ``.npz`` file.

        Parameters are converted to NumPy arrays for saving; the model itself
        stays on its current device (CPU/GPU).

        Args:
            path: Output path. A bare file name is saved under
                ``dezero/.tmp``; a path with a directory component is used
                as-is. ``.npz`` is appended when missing.
            compress: Use ``np.savez_compressed`` when True, otherwise
                ``np.savez``.
        """
        path = self._resolve_weights_path(path)
        params_dict = {}
        self._flatten_params(params_dict)

        uninitialized = [key for key, p in params_dict.items() if p.data is None]
        if uninitialized:
            raise ValueError(
                "Cannot save uninitialized parameters: "
                + ", ".join(uninitialized)
                + ". Run a forward pass first."
            )

        array_dict = {
            key: cuda.as_numpy(param.data) for key, param in params_dict.items()
        }
        saver = np.savez_compressed if compress else np.savez
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(path.parent), prefix=".dezero_", suffix=".npz"
        )
        os.close(fd)
        try:
            saver(tmp_path, **array_dict)
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def load_weights(self, path="model.npz", strict=True):
        """Load parameters from an ``.npz`` file created by ``save_weights``.

        Each parameter keeps its current device and dtype; parameters that are
        still uninitialized use the device of the first initialized parameter
        (CPU if the model has none). Gradients are cleared after loading.

        Args:
            path: Input path. A bare file name is looked up in
                ``dezero/.tmp``. ``.npz`` may be omitted.
            strict: If True, require the checkpoint keys to exactly match the
                model's parameter names. If False, load matching keys and
                ignore missing/extra keys.

        Raises:
            ValueError: If keys do not match under ``strict=True``, or if a
                parameter shape does not match the checkpoint.
            FileNotFoundError: If the checkpoint file does not exist.
        """
        path = self._resolve_weights_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Weights file not found: {path}")

        params_dict = {}
        self._flatten_params(params_dict)
        with np.load(path, allow_pickle=False) as npz:
            file_keys = set(npz.files)
            model_keys = set(params_dict)
            missing = sorted(model_keys - file_keys)
            unexpected = sorted(file_keys - model_keys)
            if strict and (missing or unexpected):
                details = []
                if missing:
                    details.append("missing keys: " + ", ".join(missing))
                if unexpected:
                    details.append("unexpected keys: " + ", ".join(unexpected))
                raise ValueError(
                    "Checkpoint does not match the model (" + "; ".join(details) + ")"
                )

            default_xp = None
            default_like = None
            for param in params_dict.values():
                if param.data is not None:
                    default_xp = cuda.get_array_module(param.data)
                    default_like = param.data
                    break

            updates = []
            for key in sorted(model_keys & file_keys):
                param = params_dict[key]
                data = npz[key]
                if param.data is not None and data.shape != param.data.shape:
                    raise ValueError(
                        f"Shape mismatch for '{key}': checkpoint {data.shape}, "
                        f"model {param.data.shape}"
                    )
                xp = (
                    cuda.get_array_module(param.data)
                    if param.data is not None
                    else (default_xp or np)
                )
                dtype = param.data.dtype if param.data is not None else data.dtype
                if xp is np:
                    array = np.array(data, dtype=dtype, copy=True)
                else:
                    like = param.data if param.data is not None else default_like
                    array = cuda.as_gpu(data, dtype=dtype, like=like)
                updates.append((param, array))

        for param, array in updates:
            param.data = array
            param.cleargrad()


class Linear(Layer):
    def __init__(self, out_size, nobias=False, dtype=np.float32, in_size=None):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size
        self.dtype = dtype

        self.W = Parameter(None, name="W")
        if nobias:
            self.b = None
        else:
            self.b = Parameter(np.zeros(out_size, dtype), name="b")
        if self.in_size is not None:
            self._initW()

    def _initW(self, xp=np, like=None):
        I, O = self.in_size, self.out_size
        if I is None or I <= 0:
            raise ValueError("in_size must be a positive integer")
        if xp is np:
            W_data = (np.random.randn(I, O) * math.sqrt(1 / I)).astype(self.dtype)
        else:
            W_data = (cuda.randn(I, O, like=like) * math.sqrt(1 / I)).astype(self.dtype)
        self.W.data = W_data
        self.W.cleargrad()
        # ``b`` is created on CPU in __init__; when the weights are lazily
        # initialized, keep bias on the same device/queue as the weights.
        if self.b is not None and self.b.data is not None:
            if xp is np:
                self.b.data = cuda.as_numpy(self.b.data)
            else:
                self.b.data = cuda.as_gpu(self.b.data, like=self.W.data)
            self.b.cleargrad()

    def forward(self, x):
        if self.W.data is None:
            self.in_size = x.shape[-1]
            xp = cuda.get_array_module(x)
            self._initW(xp, like=x)

        y = linear(x, self.W, self.b)
        return y
