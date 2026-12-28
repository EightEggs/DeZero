import os
import subprocess
import numpy as np
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from tqdm import tqdm
from pathlib import Path


def _dot_var(var, verbose=False) -> str:
    if var.data is None:
        label = var.name or ""
    elif var.name is not None:
        label = var.name
    elif var.data.ndim == 0:
        label = str(var.data.round(2))
    else:
        label = str(var.shape)
    if verbose and var.data is not None:
        label += f"\n{var.shape} {var.dtype}"
    return f'{id(var)} [label="{label}", color="orange", style="filled"]\n'


def _dot_func(func) -> str:
    name = func.__class__.__name__
    name = (
        name.replace("Add", "+")
        .replace("Sub", "-")
        .replace("Mul", "*")
        .replace("Div", "/")
    )
    label = f'{id(func)} [label="{name}", shape=hexagon, color="lightblue", style="filled"]\n'

    for x in func.inputs:
        label += f"{id(x)} -> {id(func)}\n"
    for y in func.outputs:
        label += f"{id(func)} -> {id(y())}\n"

    return label


def get_dot_graph(output, verbose=False) -> str:
    txt = (
        "digraph g {\n"
        "node [shape=oval, fontname=Arial, fontsize=15]\n"
        "edge [fontname=Arial, fontsize=15]\n"
    )

    funcs = set()
    seen_set = set()

    def add_func(f):
        if f not in seen_set:
            funcs.add(f)
            seen_set.add(f)

    add_func(output.creator)
    txt += _dot_var(output, verbose)

    while funcs:
        func = funcs.pop()
        txt += _dot_func(func)
        for x in func.inputs:
            txt += _dot_var(x, verbose)
            if x.creator is not None:
                add_func(x.creator)

    return txt + "}\n"


def plot_dot_graph(outputs, verbose=False, filename="graph.png"):
    dot_graph = get_dot_graph(outputs, verbose)

    tmp_dir = os.path.join(os.path.dirname(__file__), ".tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_file = os.path.join(tmp_dir, "tmp.dot")

    with open(tmp_file, "w", encoding="utf-8") as f:
        f.write(dot_graph)

    ext = os.path.splitext(filename)[-1][1:].lower()
    if not ext:
        raise ValueError("filename must include an extension, e.g. 'graph.png'")
    cmd = ["dot", tmp_file, "-T", ext, "-o", filename, "-Gdpi=330"]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Graphviz 'dot' command was not found. Install Graphviz to render graphs."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Graphviz failed to render {filename!r} (exit code {exc.returncode})."
        ) from exc


def reshape_sum_backward(gy, x_shape, axis, keepdims=False):
    if keepdims:
        return gy

    ndim = len(x_shape)

    if axis is None:
        return gy.reshape((1,) * ndim)

    if not isinstance(axis, (tuple, list)):
        axis = (axis,)
    else:
        axis = tuple(axis)

    if ndim == 0:
        return gy

    actual_axis = [a if a >= 0 else a + ndim for a in axis]
    shape = list(gy.shape)
    for a in sorted(actual_axis):
        shape.insert(a, 1)

    return gy.reshape(shape)


def sum_to(x: np.ndarray, shape: tuple) -> np.ndarray:
    ndim = len(shape)
    lead = x.ndim - ndim
    lead_axis = tuple(range(lead))

    axis = tuple([i + lead for i, sx in enumerate(shape) if sx == 1])
    y = x.sum(lead_axis + axis, keepdims=True)
    if lead > 0:
        y = y.squeeze(lead_axis)
    return y


def max_backward_shape(x, axis):
    """Shape to reshape ``gy``/``y`` to before broadcasting in Max.backward.

    Negative axes are normalized so that e.g. ``axis=-1`` works for any ndim.
    """
    if axis is None:
        axes = set(range(x.ndim))
    else:
        if isinstance(axis, (int, np.integer)):
            axis = (axis,)
        axes = set()
        for ax in axis:
            if not -x.ndim <= ax < x.ndim:
                raise ValueError(
                    f"axis {ax} is out of bounds for array of dimension {x.ndim}"
                )
            axes.add(ax % x.ndim)
    return [1 if i in axes else size for i, size in enumerate(x.shape)]


def pair(x):
    if isinstance(x, (int, np.integer)):
        return (x, x)
    if isinstance(x, tuple):
        if len(x) != 2:
            raise ValueError("tuple must have exactly two elements")
        return x
    raise ValueError("type(x) must be int or tuple")


def accuracy(y, t):
    from dezero.core import as_variable, as_array

    y, t = as_variable(y), as_variable(t)

    pred = y.data.argmax(axis=1).reshape(t.shape)
    acc = (pred == t.data).mean()
    return as_array(acc)


CACHE_DIR = Path(__file__).resolve().parent / ".tmp"


def get_file(url, file_name=None):
    """Download a file from the url if it is not in the cache.

    The file is cached under ``<dezero>/.tmp``.
    """
    if file_name is None:
        name = os.path.basename(urlparse(url).path)
        if not name:
            raise ValueError(f"Cannot infer file name from URL: {url}")
        file_name = name

    file_path = CACHE_DIR / file_name
    if file_path.exists():
        return str(file_path)

    file_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = file_path.with_suffix(file_path.suffix + ".part")
    print(f"Downloading: {file_name}")
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0 (DeZero)"})
        with urlopen(req, timeout=30) as resp, open(tmp_path, "wb") as f:
            content_length = resp.headers.get("Content-Length")
            try:
                total = int(content_length)
            except (TypeError, ValueError):
                total = None

            with tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=file_name,
                leave=False,
                disable=None,
            ) as pbar:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
                    pbar.update(len(chunk))

        os.replace(tmp_path, file_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    print("Done")
    return str(file_path)
