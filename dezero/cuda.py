"""GPU array backend helpers for DeZero (CuPy and Intel dpnp).

The backend is selected once at import time:
- ``DEZERO_GPU_BACKEND`` may be set to ``"auto"`` (default), ``"cupy"``,
  ``"dpnp"``, or ``"none"``/``"cpu"``.
- In ``"auto"`` mode, CuPy is preferred (NVIDIA CUDA / AMD ROCm). If CuPy is
  unavailable, DeZero falls back to ``dpnp`` + ``dpctl`` when a real SYCL GPU
  device is present.
- Explicitly requesting a backend that is unavailable raises an error instead
  of silently falling back to CPU.
"""

import os

import numpy as np

_BACKEND_ENV = "DEZERO_GPU_BACKEND"
_VALID_BACKENDS = ("auto", "cupy", "dpnp", "none", "cpu")

backend = None
gpu_enable = False
cupy = None
_dpnp = None
_dpctl = None
_dpnp_device = None


def _try_init_cupy():
    global backend, gpu_enable, cupy
    try:
        import cupy as cp
    except ImportError:
        return False
    backend = "cupy"
    gpu_enable = True
    cupy = cp
    return True


def _try_init_dpnp():
    global backend, gpu_enable, cupy, _dpnp, _dpctl, _dpnp_device
    try:
        import dpctl
        import dpnp as dp
    except ImportError:
        return False
    try:
        gpu_device = dpctl.select_gpu_device()
    except Exception:
        # dpnp may be installed on a CPU-only machine (OpenCL CPU runtime);
        # only enable GPU mode when an actual SYCL GPU device is available.
        return False
    backend = "dpnp"
    gpu_enable = True
    cupy = dp  # Backward-compatible alias for the active GPU array module.
    _dpnp = dp
    _dpctl = dpctl
    _dpnp_device = gpu_device
    return True


def _init_backend():
    requested = os.environ.get(_BACKEND_ENV, "auto").strip().lower()
    if requested not in _VALID_BACKENDS:
        raise ValueError(
            f"Invalid {_BACKEND_ENV}={requested!r}. "
            f"Expected one of: {', '.join(_VALID_BACKENDS)}."
        )
    if requested in ("none", "cpu"):
        return
    if requested == "cupy":
        if not _try_init_cupy():
            raise ImportError(
                "DEZERO_GPU_BACKEND='cupy' was requested, but CuPy is not available."
            )
        return
    if requested == "dpnp":
        if not _try_init_dpnp():
            raise RuntimeError(
                "DEZERO_GPU_BACKEND='dpnp' was requested, but dpnp/dpctl "
                "with a SYCL GPU device is not available."
            )
        return
    # auto
    if not _try_init_cupy():
        _try_init_dpnp()


_init_backend()

array_types = (np.ndarray, cupy.ndarray) if gpu_enable else (np.ndarray,)


def _unwrap_variable(x):
    """Return the underlying array if ``x`` is a Variable."""
    from dezero.core import Variable

    if isinstance(x, Variable):
        return x.data
    return x


def _dpnp_placement_kwargs(like=None):
    """Return keyword arguments placing a new dpnp array on the right queue.

    When ``like`` is already a ``dpnp.ndarray``, reuse its ``sycl_queue`` so
    binary ops never fail with ``ExecutionPlacementError``. Otherwise target
    the default cached GPU device queue selected at import time.
    """
    like = _unwrap_variable(like)
    if _dpnp is not None and isinstance(like, _dpnp.ndarray):
        return {"sycl_queue": like.sycl_queue}
    return {"device": _dpnp_device}


def is_gpu_array(x):
    """Return True if ``x`` (or ``x.data``) is an array on the GPU backend."""
    x = _unwrap_variable(x)
    if not gpu_enable or x is None:
        return False
    return isinstance(x, cupy.ndarray)


def same_device(a, b):
    """Return True if ``a`` and ``b`` live on the same module/device/queue."""
    a = _unwrap_variable(a)
    b = _unwrap_variable(b)
    if a is None or b is None:
        return a is None and b is None
    if get_array_module(a) is not get_array_module(b):
        return False
    if (
        backend == "dpnp"
        and isinstance(a, _dpnp.ndarray)
        and isinstance(b, _dpnp.ndarray)
    ):
        return a.sycl_queue == b.sycl_queue
    if (
        backend == "cupy"
        and isinstance(a, cupy.ndarray)
        and isinstance(b, cupy.ndarray)
    ):
        return a.device.id == b.device.id
    return True


def device_name(x=None):
    """Return a human-readable device name for ``x`` or the active backend."""
    x = _unwrap_variable(x)
    if x is not None and isinstance(x, np.ndarray):
        return "cpu"
    if not gpu_enable:
        return "cpu"
    if backend == "dpnp":
        dev = x.sycl_device if isinstance(x, _dpnp.ndarray) else _dpnp_device
        return dev.name.strip()
    if backend == "cupy":
        try:
            props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)
            name = props.get("name", b"cuda")
            return name.decode() if isinstance(name, bytes) else str(name)
        except Exception:
            return "cupy"
    return "cpu"


def get_array_module(x):
    """Return the array module (``numpy`` or the active GPU module) for ``x``.

    Args:
        x: A Variable, NumPy array, GPU array, scalar, or ``None``.

    Returns:
        ``numpy``, ``cupy``, or ``dpnp``.
    """
    x = _unwrap_variable(x)
    if not gpu_enable or x is None:
        return np
    if backend == "cupy":
        return cupy.get_array_module(x)
    if isinstance(x, _dpnp.ndarray):
        return _dpnp
    return np


def as_numpy(x):
    """Convert ``x`` to a NumPy array.

    Args:
        x: A Variable, NumPy array, GPU array, or scalar.

    Returns:
        A NumPy array (or ``None`` if ``x`` is ``None``).
    """
    x = _unwrap_variable(x)
    if x is None:
        return None
    if np.isscalar(x):
        return np.array(x)
    if isinstance(x, np.ndarray):
        return x
    if gpu_enable and isinstance(x, cupy.ndarray):
        return cupy.asnumpy(x)
    return np.asarray(x)


def as_gpu(x, dtype=None, like=None):
    """Convert ``x`` to an array on the active GPU backend.

    Args:
        x: A Variable, NumPy array, GPU array, or scalar.
        dtype: Optional target dtype.
        like: Optional GPU array whose SYCL queue should be matched (dpnp).

    Returns:
        A GPU array (or ``None`` if ``x`` is ``None``).

    Raises:
        RuntimeError: If no GPU backend is available.
    """
    x = _unwrap_variable(x)
    if x is None:
        return None
    if not gpu_enable:
        raise RuntimeError(
            "No GPU backend is available. Install CuPy (CUDA/ROCm) or "
            "dpnp/dpctl (Intel GPU) to use GPU features."
        )
    if backend == "dpnp":
        kwargs = _dpnp_placement_kwargs(like)
        if dtype is not None:
            kwargs["dtype"] = dtype
        return _dpnp.asarray(x, **kwargs)
    if dtype is not None:
        return cupy.asarray(x, dtype=dtype)
    return cupy.asarray(x)


def as_cupy(x):
    """Convert ``x`` to a GPU array (backward-compatible alias for ``as_gpu``)."""
    return as_gpu(x)


def zeros(shape, dtype=np.float32, like=None):
    """Create a zero-filled array matching the module/queue of ``like``."""
    xp = get_array_module(like)
    if xp is np:
        return np.zeros(shape, dtype=dtype)
    if backend == "dpnp":
        return _dpnp.zeros(shape, dtype=dtype, **_dpnp_placement_kwargs(like))
    return xp.zeros(shape, dtype=dtype)


def eye(n, dtype=np.float32, like=None):
    """Create an identity matrix matching the module/queue of ``like``."""
    xp = get_array_module(like)
    if xp is np:
        return np.eye(n, dtype=dtype)
    if backend == "dpnp":
        return _dpnp.eye(n, dtype=dtype, **_dpnp_placement_kwargs(like))
    return xp.eye(n, dtype=dtype)


def arange(stop, dtype=None, like=None):
    """Create a 1-D range array matching the module/queue of ``like``."""
    xp = get_array_module(like)
    if xp is np:
        return np.arange(stop, dtype=dtype)
    if backend == "dpnp":
        kwargs = _dpnp_placement_kwargs(like)
        if dtype is not None:
            kwargs["dtype"] = dtype
        return _dpnp.arange(stop, **kwargs)
    return xp.arange(stop, dtype=dtype)


def randn(*shape, like=None):
    """Create standard-normal samples matching the module/queue of ``like``."""
    xp = get_array_module(like)
    if xp is np:
        return np.random.randn(*shape)
    if backend == "dpnp":
        return _dpnp.random.randn(*shape, **_dpnp_placement_kwargs(like))
    return xp.random.randn(*shape)


def rand(*shape, like=None):
    """Create uniform samples in [0, 1) matching the module/queue of ``like``."""
    xp = get_array_module(like)
    if xp is np:
        return np.random.rand(*shape)
    if backend == "dpnp":
        return _dpnp.random.rand(*shape, **_dpnp_placement_kwargs(like))
    return xp.random.rand(*shape)


def _slices_to_numpy(slices):
    if isinstance(slices, tuple):
        return tuple(_slices_to_numpy(s) for s in slices)
    if isinstance(slices, list):
        return [_slices_to_numpy(s) for s in slices]
    if is_gpu_array(slices):
        return as_numpy(slices)
    return slices


def scatter_add(target, slices, value):
    """In-place unbuffered ``target[slices] += value`` across backends."""
    xp = get_array_module(target)
    if xp is np:
        np.add.at(target, slices, value)
        return target
    if hasattr(xp.add, "at"):
        xp.add.at(target, slices, value)
        return target
    if hasattr(xp, "scatter_add"):
        xp.scatter_add(target, slices, value)
        return target
    # Fallback for backends (such as dpnp) that do not expose add.at or
    # scatter_add yet. Keep the result on the target array's original device
    # and queue.
    target_np = as_numpy(target).copy()
    np.add.at(target_np, _slices_to_numpy(slices), as_numpy(value))
    target[...] = as_gpu(target_np, dtype=target.dtype, like=target)
    return target
