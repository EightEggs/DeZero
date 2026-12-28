import numpy as np
from typing import Callable

from dezero import cuda
from dezero.core import Parameter


class Optimizer:
    def __init__(self):
        self.target = None
        self.hooks = []

    def setup(self, target):
        if not hasattr(target, "params"):
            raise TypeError("target must have a params() method")
        self.target = target
        return self

    def update(self):
        if self.target is None:
            raise RuntimeError("call setup() before update()")
        params = [p for p in self.target.params() if p.grad is not None]

        for f in self.hooks:
            f(params)

        for p in params:
            self.update_one(p)

    def update_one(self, param):
        raise NotImplementedError()

    def add_hook(self, f: Callable):
        if not callable(f):
            raise TypeError("hook must be callable")
        self.hooks.append(f)
        return self


class SGD(Optimizer):
    def __init__(self, lr: float = 0.01) -> None:
        super().__init__()
        self.lr = lr

    def update_one(self, param: "Parameter") -> None:
        param.data -= self.lr * param.grad.data


class MomentumSGD(Optimizer):
    def __init__(self, lr: float = 0.01, momentum: float = 0.9) -> None:
        super().__init__()
        self.lr = lr
        self.momentum = momentum
        self.vs: dict[int, np.ndarray] = {}

    def update_one(self, param: "Parameter") -> None:
        key = id(param)
        v = self.vs.get(key)
        if v is None:
            xp = cuda.get_array_module(param.data)
            v = xp.zeros_like(param.data)
            self.vs[key] = v

        v[:] = self.momentum * v - self.lr * param.grad.data
        param.data += v


class AdaGrad(Optimizer):
    def __init__(self, lr: float = 0.001, eps: float = 1e-8) -> None:
        super().__init__()
        self.lr = lr
        self.eps = eps
        self.h: dict[int, np.ndarray] = {}

    def update_one(self, param: "Parameter") -> None:
        key = id(param)
        h = self.h.get(key)
        if h is None:
            xp = cuda.get_array_module(param.data)
            h = xp.zeros_like(param.data)
            self.h[key] = h

        xp = cuda.get_array_module(param.data)
        grad = param.grad.data
        h[:] += grad**2
        param.data -= self.lr * grad / (xp.sqrt(h) + self.eps)


class RMSprop(Optimizer):
    def __init__(
        self, lr: float = 0.01, decay_rate: float = 0.99, eps: float = 1e-8
    ) -> None:
        super().__init__()
        self.lr = lr
        self.decay_rate = decay_rate
        self.eps = eps
        self.ms: dict[int, np.ndarray] = {}

    def update_one(self, param: "Parameter") -> None:
        key = id(param)
        ms = self.ms.get(key)
        if ms is None:
            xp = cuda.get_array_module(param.data)
            ms = xp.zeros_like(param.data)
            self.ms[key] = ms

        xp = cuda.get_array_module(param.data)
        grad = param.grad.data
        ms[:] = self.decay_rate * ms + (1 - self.decay_rate) * grad**2
        param.data -= self.lr * grad / (xp.sqrt(ms) + self.eps)


class AdaDelta(Optimizer):
    def __init__(self, rho: float = 0.95, eps: float = 1e-6) -> None:
        super().__init__()
        self.rho = rho
        self.eps = eps
        self.ms: dict[int, np.ndarray] = {}
        self.vhat: dict[int, np.ndarray] = {}

    def update_one(self, param: "Parameter") -> None:
        key = id(param)
        xp = cuda.get_array_module(param.data)
        ms = self.ms.get(key)
        if ms is None:
            ms = xp.zeros_like(param.data)
            self.ms[key] = ms
        vhat = self.vhat.get(key)
        if vhat is None:
            vhat = xp.zeros_like(param.data)
            self.vhat[key] = vhat

        grad = param.grad.data
        ms[:] = self.rho * ms + (1 - self.rho) * grad**2
        delta = (xp.sqrt(vhat + self.eps) / xp.sqrt(ms + self.eps)) * grad
        vhat[:] = self.rho * vhat + (1 - self.rho) * delta**2
        param.data -= delta


class Adam(Optimizer):
    def __init__(
        self,
        alpha: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m: dict[int, np.ndarray] = {}
        self.v: dict[int, np.ndarray] = {}
        self.t: dict[int, int] = {}

    def update_one(self, param: "Parameter") -> None:
        key = id(param)
        xp = cuda.get_array_module(param.data)
        m = self.m.get(key)
        if m is None:
            m = xp.zeros_like(param.data)
            self.m[key] = m
        v = self.v.get(key)
        if v is None:
            v = xp.zeros_like(param.data)
            self.v[key] = v
        t = self.t.get(key, 0) + 1
        self.t[key] = t

        grad = param.grad.data
        m[:] = self.beta1 * m + (1 - self.beta1) * grad
        v[:] = self.beta2 * v + (1 - self.beta2) * grad**2

        m_hat = m / (1 - self.beta1**t)
        v_hat = v / (1 - self.beta2**t)

        param.data -= self.alpha * m_hat / (xp.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    """Adam + decoupled weight decay"""

    def __init__(
        self,
        alpha: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(alpha, beta1, beta2, eps)
        self.weight_decay = weight_decay

    def update_one(self, param: "Parameter") -> None:
        param.data -= self.alpha * self.weight_decay * param.data
        super().update_one(param)
