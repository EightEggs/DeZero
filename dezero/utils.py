import os
import subprocess
import numpy as np


def _dot_var(var, verbose=False) -> str:
    if var.data is None:
        label = var.name or ""
    elif var.name is not None:
        label = var.name
    elif np.ndim(var.data) == 0:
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
    if not os.path.exists(tmp_dir):
        os.mkdir(tmp_dir)
    tmp_file = os.path.join(tmp_dir, "tmp.dot")

    with open(tmp_file, "w") as f:
        f.write(dot_graph)

    ext = os.path.splitext(filename)[-1][1:].lower()
    cmd = f"dot {tmp_file} -T {ext} -o {filename} -Gdpi=330"
    subprocess.run(cmd, shell=True)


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


def pair(x):
    if isinstance(x, int):
        return (x, x)
    elif isinstance(x, tuple):
        assert len(x) == 2
        return x
    else:
        raise ValueError("type(x) must be int or tuple")


def accuracy(y, t):
    from dezero.core import as_variable, as_array

    y, t = as_variable(y), as_variable(t)

    pred = y.data.argmax(axis=1).reshape(t.shape)
    acc = (pred == t.data).mean()
    return as_array(acc)
