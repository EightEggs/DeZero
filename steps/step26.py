if "__file__" in globals():
    import os, sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


import subprocess
from tkinter import N

import numpy as np
from dezero import Variable, Function


def _dot_var(var: Variable, verbose=False) -> str:
    name = (var.name + "=" + str(var.data.round(2))) if var.name is not None else ""
    if var.name is None and type(var.data) is np.ndarray:
        name = f"{var.data.round(2)}"
    if verbose and var.data is not None:
        name += f": {var.shape} {var.dtype}"

    return f'{id(var)} [label="{name}", color="orange", style="filled"]\n'


def _dot_func(func: Function) -> str:
    name = func.__class__.__name__
    name = name.replace('Add', '+').replace('Sub', '-').replace('Mul', '*').replace('Div', '/')
    label = (
        f'{id(func)} [label="{name}", shape=hexagon, color="lightblue", style="filled"]\n'
    )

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


def plot_dot_graph(outputs: list[Variable], verbose=False, filename="graph.png"):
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


if __name__ == "__main__":
    x = Variable(np.array([2, 3, 4]))

    def f(x):
        return x**2 + 4 * x + 1/x - 1

    y = f(x)
    z = y**0.5 - 2 * y
    z.backward()
    x.name = "x"
    y.name = "y"
    z.name = "z"
    plot_dot_graph(z, verbose=True)
