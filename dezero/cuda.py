"""CuPy helpers that let DeZero run on either NumPy or CuPy arrays.

The public API mirrors the original DeZero implementation, but keeps this
module free of circular imports by importing ``Variable`` lazily.
"""

import numpy as np

gpu_enable = True
try:
    import cupy as cp
    cupy = cp
except ImportError:
    gpu_enable = False
    cp = None
    cupy = None

array_types = (np.ndarray, cp.ndarray) if gpu_enable else (np.ndarray,)


def _unwrap_variable(x):
    """Return the underlying array if ``x`` is a Variable."""
    from dezero.core import Variable

    if isinstance(x, Variable):
        return x.data
    return x


def get_array_module(x):
    """Return the array module (``numpy`` or ``cupy``) for ``x``.

    Args:
        x: A Variable, NumPy array, CuPy array, scalar, or ``None``.

    Returns:
        The ``numpy`` or ``cupy`` module.
    """
    x = _unwrap_variable(x)
    if not gpu_enable or x is None:
        return np
    return cp.get_array_module(x)


def as_numpy(x):
    """Convert ``x`` to a NumPy array.

    Args:
        x: A Variable, NumPy array, CuPy array, or scalar.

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
    if gpu_enable and isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return np.asarray(x)


def as_cupy(x):
    """Convert ``x`` to a CuPy array.

    Args:
        x: A Variable, NumPy array, CuPy array, or scalar.

    Returns:
        A CuPy array (or ``None`` if ``x`` is ``None``).

    Raises:
        RuntimeError: If CuPy cannot be imported.
    """
    x = _unwrap_variable(x)
    if x is None:
        return None
    if not gpu_enable:
        raise RuntimeError(
            "CuPy cannot be loaded. Install CuPy to use GPU features."
        )
    return cp.asarray(x)
