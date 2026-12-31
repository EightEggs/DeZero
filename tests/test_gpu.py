import copy
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import dezero
from dezero import Variable, Parameter, cuda, core, dropout, no_grad, test_mode
from dezero.core import Config
from dezero.core import max as dz_max, min as dz_min, clip as dz_clip
from dezero.layers import Linear
from dezero.models import MLP
from dezero.optimizers import (
    SGD,
    MomentumSGD,
    AdaGrad,
    RMSprop,
    AdaDelta,
    Adam,
    AdamW,
)
from dezero.datasets import Spiral, DataLoader
from dezero.transforms import Normalize, Flatten, RandomHorizontalFlip, ToPIL

cp = cuda.cupy  # active GPU array module (CuPy or dpnp); None when unavailable


def to_np(x):
    if isinstance(x, Variable):
        x = x.data
    return cuda.as_numpy(x)


@unittest.skipUnless(cuda.gpu_enable, "No GPU backend is available")
class TestGpuAdaptation(unittest.TestCase):
    def assert_close(self, name, a, b, rtol=1e-5, atol=1e-6):
        na, nb = to_np(a), to_np(b)
        np.testing.assert_allclose(
            na, nb, rtol=rtol, atol=atol, err_msg=f"{name} mismatch"
        )

    def run_unary(self, fn, data):
        results = []
        for xp in (np, cp):
            x = Variable(xp.asarray(data, dtype=xp.float64))
            y = fn(x)
            y.backward()
            results.append((to_np(y.data), to_np(x.grad.data)))
        self.assertEqual(results[0][0].shape, results[1][0].shape)
        self.assert_close("forward", results[0][0], results[1][0])
        self.assert_close("backward", results[0][1], results[1][1])

    def run_binary(self, fn, a, b):
        results = []
        for xp in (np, cp):
            xa = Variable(xp.asarray(a, dtype=xp.float64))
            xb = Variable(xp.asarray(b, dtype=xp.float64))
            y = fn(xa, xb)
            y.backward()
            results.append(
                (to_np(y.data), to_np(xa.grad.data), to_np(xb.grad.data))
            )
        self.assert_close("forward", results[0][0], results[1][0])
        self.assert_close("grad_a", results[0][1], results[1][1])
        self.assert_close("grad_b", results[0][2], results[1][2])

    def test_unary_functions(self):
        data = np.array([[-1.5, 0.3, 2.0], [0.7, -0.2, 1.1]], dtype=np.float64)
        positive = np.abs(data) + 0.2
        cases = [
            (core.exp, data),
            (dezero.sin, data),
            (dezero.cos, data),
            (dezero.tanh, data),
            (dezero.sigmoid, data),
            (dezero.relu, data),
            (lambda x: -x, data),
            (lambda x: dezero.sin(x) * dezero.cos(x), data),
            (dezero.tan, data * 0.4),
            (dezero.softmax, data),
            (dezero.log_softmax, data),
            (core.log, positive),
            (lambda x: x ** 2, positive),
            (lambda x: 2.0 ** x, data),
            (lambda x: x / 2.0, data),
            (lambda x: 2.0 / (x + 3.0), data),
            (lambda x: x - 1.0, data),
            (lambda x: 1.0 - x, data),
            (lambda x: 1.0 + x, data),
            (lambda x: 3.0 * x, data),
        ]
        for fn, d in cases:
            self.run_unary(fn, d)

    def test_float32_dtype_preserved(self):
        x = Variable(cp.asarray([1.0, 2.0, 3.0], dtype=cp.float32))
        for y in (
            x * 2,
            x * 2.0,
            x + 1,
            x - 1.0,
            x / 2,
            1 - x,
            x ** 2,
            2.0 ** x,
        ):
            self.assertEqual(y.dtype, cp.float32)

        size = 6
        lin = Linear(4, in_size=3).to_gpu()
        xg = Variable(cp.ones((size, 3), dtype=cp.float32))
        yg = lin(xg)
        self.assertEqual(lin.W.dtype, cp.float32)
        self.assertEqual(lin.b.dtype, cp.float32)
        self.assertEqual(yg.dtype, cp.float32)

        labels = cp.asarray([0, 1, 2, 3, 0, 1], dtype=cp.int64)
        loss = dezero.softmax_cross_entropy(yg, labels)
        self.assertEqual(loss.dtype, cp.float32)
        loss.backward()
        for p in lin.params():
            self.assertEqual(p.grad.data.dtype, cp.float32)
        AdamW(0.01).setup(lin).update()
        for p in lin.params():
            self.assertEqual(p.data.dtype, cp.float32)

        # lazy initialization on GPU keeps the configured float32 dtype
        lazy = Linear(4).to_gpu()
        lazy(xg)
        self.assertEqual(lazy.W.dtype, cp.float32)
        self.assertEqual(lazy.b.dtype, cp.float32)

    def test_dropout_gpu_and_test_mode(self):
        ratio = 0.25
        scale = 1.0 / (1.0 - ratio)
        x = Variable(cp.ones((2000,), dtype=cp.float32))
        y = dropout(x, ratio)
        self.assertIsInstance(y.data, cp.ndarray)
        self.assertEqual(y.data.dtype, cp.float32)

        y_np = to_np(y.data)
        kept = y_np > 0
        np.testing.assert_allclose(y_np[kept], scale, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(y_np[~kept], 0.0)
        drop_rate = float(np.mean(~kept))
        self.assertGreater(drop_rate, 0.15)
        self.assertLess(drop_rate, 0.35)

        y.sum().backward()
        self.assertIsInstance(x.grad.data, cp.ndarray)
        self.assertEqual(x.grad.data.dtype, cp.float32)
        np.testing.assert_allclose(to_np(x.grad.data), y_np)

        with test_mode():
            y_test = dropout(x, ratio)
            self.assertIs(y_test, x)
            np.testing.assert_allclose(to_np(y_test.data), 1.0)

            raw = cp.ones((3,), dtype=cp.float32)
            y_raw = dropout(raw, ratio)
            self.assertIsInstance(y_raw.data, cp.ndarray)
            self.assertEqual(y_raw.data.dtype, cp.float32)
            np.testing.assert_allclose(to_np(y_raw.data), 1.0)

    def test_binary_broadcast_matmul_linear(self):
        a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        b = np.array([[0.5], [2.0]])
        for fn in (
            lambda x, y: x + y,
            lambda x, y: x - y,
            lambda x, y: x * y,
            lambda x, y: x / y,
        ):
            self.run_binary(fn, a, b)

        w = np.array([[1.0, -1.0], [2.0, 0.5], [0.0, 3.0]])
        self.run_binary(lambda x, y: dezero.matmul(x, y), a, w)
        self.run_binary(lambda x, y: core.linear(x, y), a, w)

    def test_scalar_operands_and_devices(self):
        xg = Variable(cp.asarray([1.0, 2.0, 3.0]))
        y = xg * 2 + 1
        y.backward()
        self.assert_close("scalar chain grad", xg.grad.data, [2.0, 2.0, 2.0])

        const_np = np.array([1.0, 2.0, 3.0])
        yg = xg + const_np
        self.assertIsInstance(yg.data, cp.ndarray)

        with self.assertRaises(TypeError):
            Variable(cp.asarray([1.0])) + Variable(np.array([1.0]))

        v = Variable(np.array([1.0, 2.0]))
        self.assertIs(v.to_gpu(), v)
        self.assertIsInstance(v.data, cp.ndarray)
        self.assertIs(v.to_cpu(), v)
        self.assertIsInstance(v.data, np.ndarray)

        self.assertEqual(repr(Variable(None)), "Variable(None)")

    def test_shape_operations(self):
        data = np.array([[-1.5, 0.3, 2.0], [0.7, -0.2, 1.1]], dtype=np.float64)
        self.run_unary(lambda x: x.transpose(), data)
        self.run_unary(lambda x: x.T, data)
        self.run_unary(lambda x: x.reshape((3, 2)), data)
        self.run_unary(lambda x: x.sum(), data)
        self.run_unary(lambda x: x.sum(axis=0), data)
        self.run_unary(lambda x: x.sum(axis=1, keepdims=True), data)
        self.run_unary(lambda x: dezero.sum_to(x, (1, 3)), data)

    def test_max_min_clip(self):
        data = np.array([[-1.5, 0.3, 2.0], [0.7, -0.2, 1.1]], dtype=np.float64)
        for fn in (
            lambda x: dz_max(x),
            lambda x: dz_max(x, axis=1),
            lambda x: dz_max(x, axis=-1),
            lambda x: dz_max(x, axis=(0, 1)),
            lambda x: dz_max(x, axis=-1, keepdims=True),
            lambda x: dz_min(x, axis=1),
            lambda x: dz_min(x, axis=-1),
        ):
            self.run_unary(fn, data)
        self.run_unary(lambda x: dz_clip(x, -1.0, 1.0), data)
        self.run_unary(lambda x: dz_clip(x, 0.0, None), data)

    def test_getitem(self):
        data = np.array([[-1.5, 0.3, 2.0], [0.7, -0.2, 1.1]], dtype=np.float64)
        for fn in (
            lambda x: x[0],
            lambda x: x[:, 1],
            lambda x: x[[0, 1, 0]],
            lambda x: x[:, [2, 0]],
        ):
            self.run_unary(fn, data)

        results = []
        for xp in (np, cp):
            x = Variable(xp.asarray(data))
            y = x[x.data > 0]
            y.backward()
            results.append((to_np(y.data), to_np(x.grad.data)))
        self.assert_close("mask forward", results[0][0], results[1][0])
        self.assert_close("mask backward", results[0][1], results[1][1])

        results = []
        for xp in (np, cp):
            x = Variable(xp.asarray([1.0, 2.0, 3.0, 4.0]))
            y = x[xp.array([0, 2, 2])]
            y.backward()
            results.append((to_np(y.data), to_np(x.grad.data)))
        self.assert_close("repeat index forward", results[0][0], results[1][0])
        self.assert_close("repeat index backward", results[0][1], results[1][1])

    def test_losses(self):
        fa = np.array([[1.0, 2.0, 0.5], [-1.0, 0.3, 1.5]])
        fb = np.array([[0.5, 1.0, 0.0], [0.2, -0.3, 0.9]])
        results = []
        for xp in (np, cp):
            x0 = Variable(xp.asarray(fa))
            x1 = Variable(xp.asarray(fb))
            y = dezero.mean_squared_error(x0, x1)
            y.backward()
            results.append(
                (to_np(y.data), to_np(x0.grad.data), to_np(x1.grad.data))
            )
        self.assert_close("mse forward", results[0][0], results[1][0])
        self.assert_close("mse grad0", results[0][1], results[1][1])
        self.assert_close("mse grad1", results[0][2], results[1][2])

        t = np.array([0, 2])  # NumPy labels with CuPy logits should also work
        results = []
        for xp in (np, cp):
            x = Variable(xp.asarray(fa))
            y = dezero.softmax_cross_entropy(x, t)
            y.backward()
            results.append((to_np(y.data), to_np(x.grad.data)))
        self.assert_close("ce forward", results[0][0], results[1][0])
        self.assert_close("ce backward", results[0][1], results[1][1])

    def test_layers_and_training_parity(self):
        data = np.array([[-1.5, 0.3, 2.0], [0.7, -0.2, 1.1]], dtype=np.float32)
        lin = Linear(3, in_size=None)
        yg = lin(Variable(cp.asarray(data)))
        self.assertIsInstance(lin.W.data, cp.ndarray)
        self.assertIsInstance(lin.b.data, cp.ndarray)
        self.assertIsInstance(yg.data, cp.ndarray)

        # Raw (unwrapped) GPU array input must also lazily initialize on GPU
        mlp_raw = MLP((4, 3), activation=dezero.relu).to_gpu()
        y_raw = mlp_raw(cp.asarray(data))
        self.assertIsInstance(y_raw.data, cp.ndarray)
        self.assertTrue(all(isinstance(p.data, cp.ndarray) for p in mlp_raw.params()))

        rng = np.random.default_rng(0)
        X = rng.normal(size=(32, 5)).astype(np.float32)
        T = rng.integers(0, 3, size=32)
        np.random.seed(0)
        model_cpu = MLP([8, 8, 3], activation=dezero.sigmoid)
        _ = model_cpu(Variable(X[:1]))
        model_gpu = copy.deepcopy(model_cpu).to_gpu()
        self.assertTrue(
            all(isinstance(p.data, cp.ndarray) for p in model_gpu.params())
        )
        self.assertTrue(
            all(isinstance(p.data, np.ndarray) for p in model_cpu.params())
        )

        y_cpu = model_cpu(Variable(X))
        y_gpu = model_gpu(Variable(cp.asarray(X)))
        self.assert_close("MLP forward", y_cpu.data, y_gpu.data, rtol=1e-4, atol=1e-5)

        loss_cpu = dezero.softmax_cross_entropy(y_cpu, T)
        loss_gpu = dezero.softmax_cross_entropy(y_gpu, cp.asarray(T))
        loss_cpu.backward()
        loss_gpu.backward()
        self.assert_close("MLP loss", loss_cpu.data, loss_gpu.data, rtol=1e-4, atol=1e-5)
        for p, q in zip(model_cpu.params(), model_gpu.params()):
            self.assert_close("MLP grad", p.grad.data, q.grad.data, rtol=1e-4, atol=1e-5)

        opt_cpu = AdamW(0.01).setup(model_cpu)
        opt_gpu = AdamW(0.01).setup(model_gpu)
        opt_cpu.update()
        opt_gpu.update()
        for p, q in zip(model_cpu.params(), model_gpu.params()):
            self.assert_close("AdamW param", p.data, q.data, rtol=1e-4, atol=1e-5)

    def test_layer_device_roundtrip(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(4, 5)).astype(np.float32)
        model = MLP((8, 3), activation=dezero.relu)
        ref = model(Variable(X)).data.copy()
        self.assertIs(model.to_gpu(), model)
        self.assertTrue(
            all(isinstance(p.data, cp.ndarray) for p in model.params())
        )
        y = model(Variable(cp.asarray(X)))
        self.assert_close("GPU forward", ref, y.data)

        self.assertIs(model.to_cpu(), model)
        self.assertTrue(
            all(isinstance(p.data, np.ndarray) for p in model.params())
        )
        y2 = model(Variable(X))
        self.assert_close("CPU forward after roundtrip", ref, y2.data)

    def test_lazy_linear_bias_follows_input_device(self):
        X = np.ones((2, 3), dtype=np.float32)

        # GPU model with lazy W, called with a CPU input -> everything moves to CPU
        lin_cpu = Linear(4).to_gpu()
        lin_cpu(Variable(X))
        self.assertTrue(
            all(isinstance(p.data, np.ndarray) for p in lin_cpu.params())
        )

        # CPU model with lazy W, called with a GPU input -> everything moves to GPU
        lin_gpu = Linear(4)
        lin_gpu(Variable(cp.asarray(X)))
        self.assertTrue(
            all(isinstance(p.data, cp.ndarray) for p in lin_gpu.params())
        )

    def test_weights_save_load_gpu(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(6, 5)).astype(np.float32)
        T = np.array([0, 2, 1, 0, 2, 1], dtype=np.int32)

        model = MLP((8, 3), activation=dezero.relu).to_gpu()
        y = model(Variable(cp.asarray(X)))
        ref = to_np(y.data)

        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "gpu_weights")
            model.save_weights(path)
            self.assertTrue(os.path.isfile(path + ".npz"))
            # saving must not move the GPU model to CPU
            self.assertTrue(
                all(isinstance(p.data, cp.ndarray) for p in model.params())
            )

            # fresh GPU model (lazy W) loads directly to GPU
            restored = MLP((8, 3), activation=dezero.relu).to_gpu()
            self.assertIsNone(restored.layers[0].W.data)
            restored.load_weights(path)
            self.assertTrue(
                all(isinstance(p.data, cp.ndarray) for p in restored.params())
            )
            self.assertEqual(restored.layers[0].W.dtype, cp.float32)
            y2 = restored(Variable(cp.asarray(X)))
            self.assert_close("loaded GPU forward", ref, y2.data)

            # loaded model is trainable on GPU
            loss = dezero.softmax_cross_entropy(y2, cp.asarray(T))
            loss.backward()
            for p in restored.params():
                self.assertIsNotNone(p.grad)
                self.assertIsInstance(p.grad.data, cp.ndarray)
                self.assertEqual(p.grad.data.dtype, cp.float32)

            # loading the same file into a CPU model yields NumPy arrays
            restored_cpu = MLP((8, 3), activation=dezero.relu)
            restored_cpu.load_weights(path)
            self.assertTrue(
                all(isinstance(p.data, np.ndarray) for p in restored_cpu.params())
            )
            y3 = restored_cpu(Variable(X))
            self.assert_close("loaded CPU forward", ref, y3.data)

    def test_cuda_helpers(self):
        arr_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        arr_gpu = cuda.as_cupy(arr_np)
        self.assertIsInstance(arr_gpu, cp.ndarray)
        self.assertIs(cuda.get_array_module(arr_gpu), cp)
        self.assertIs(cuda.get_array_module(Variable(arr_gpu)), cp)
        self.assertIsInstance(cuda.as_numpy(arr_gpu), np.ndarray)
        np.testing.assert_allclose(cuda.as_numpy(arr_gpu), arr_np)
        self.assertIsNone(cuda.as_cupy(None))
        self.assertIsNone(cuda.as_numpy(None))
        self.assertIsInstance(cuda.array_types, tuple)
        self.assertIn(cp.ndarray, cuda.array_types)

    def test_optimizer_parity(self):
        init = np.array([[1.0, -2.0], [0.5, 3.0]], dtype=np.float64)
        grads = [
            np.array([[0.1, -0.2], [0.3, 0.4]]),
            np.array([[0.2, 0.1], [-0.1, 0.2]]),
        ]
        for Opt in (SGD, MomentumSGD, AdaGrad, RMSprop, AdaDelta, Adam, AdamW):
            results = []
            for xp in (np, cp):
                p = Parameter(xp.array(init))  # copy; optimizers update in place
                opt = Opt()
                for g in grads:
                    p.grad = Variable(xp.asarray(g))
                    opt.update_one(p)
                results.append(to_np(p.data))
            self.assert_close(Opt.__name__, results[0], results[1])

    def test_dataloader_gpu(self):
        ds = Spiral(train=True)
        loader_cpu = DataLoader(ds, batch_size=32, shuffle=False, gpu=False)
        loader_gpu = DataLoader(ds, batch_size=32, shuffle=False, gpu=True)
        xb, tb = next(iter(loader_cpu))
        xg, tg = next(iter(loader_gpu))
        self.assertIsInstance(xb, np.ndarray)
        self.assertIsInstance(tb, np.ndarray)
        self.assertIsInstance(xg, cp.ndarray)
        self.assertIsInstance(tg, cp.ndarray)
        self.assert_close("DataLoader x", xb, xg)
        self.assert_close("DataLoader t", tb, tg)

        self.assertIs(loader_gpu.to_cpu(), loader_gpu)
        xb2, tb2 = next(iter(loader_gpu))
        self.assertIsInstance(xb2, np.ndarray)
        self.assertIsInstance(tb2, np.ndarray)
        self.assert_close("DataLoader to_cpu x", xb, xb2)
        self.assertIs(loader_gpu.to_gpu(), loader_gpu)
        xg2, _ = next(iter(loader_gpu))
        self.assertIsInstance(xg2, cp.ndarray)

    def test_transforms_and_accuracy(self):
        arr = np.arange(24, dtype=np.float64).reshape(3, 2, 4)
        normalize = Normalize([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
        self.assert_close("Normalize", normalize(arr), normalize(cp.asarray(arr)))
        self.assert_close("Flatten", Flatten()(arr), Flatten()(cp.asarray(arr)))

        raw = np.random.default_rng(0).integers(0, 255, (3, 8, 8), dtype=np.uint8)
        img = ToPIL()(cp.asarray(raw))
        self.assertEqual(img.size, (8, 8))
        flipped = RandomHorizontalFlip(p=1.0)(cp.asarray(raw))
        self.assertIsInstance(flipped, cp.ndarray)
        np.testing.assert_array_equal(to_np(flipped), raw[..., ::-1])

        y = Variable(cp.asarray([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]]))
        t = cp.asarray([0, 2])
        self.assert_close("accuracy", dezero.accuracy(y, t), np.array(1.0))

    def test_no_grad_restores_previous_value(self):
        Config.enable_backprop = False
        try:
            with no_grad():
                self.assertFalse(Config.enable_backprop)
            self.assertFalse(Config.enable_backprop)
        finally:
            Config.enable_backprop = True

    def test_backend_helpers_and_scatter_add(self):
        self.assertIn(cuda.backend, ("cupy", "dpnp"))
        self.assertIsInstance(cuda.device_name(), str)
        self.assertNotEqual(cuda.device_name(), "cpu")

        arr_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        arr_gpu = cuda.as_gpu(arr_np)
        self.assertTrue(cuda.is_gpu_array(arr_gpu))
        self.assertFalse(cuda.is_gpu_array(arr_np))
        self.assertFalse(cuda.is_gpu_array(None))
        self.assertIs(cuda.as_gpu(arr_gpu), arr_gpu)
        self.assertTrue(cuda.same_device(arr_gpu, arr_gpu))
        self.assertFalse(cuda.same_device(arr_gpu, arr_np))

        target = cuda.zeros((4,), dtype=np.float32, like=arr_gpu)
        indices = cuda.as_gpu(np.array([0, 2, 2, 0], dtype=np.int64), like=arr_gpu)
        values = cuda.as_gpu(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), like=arr_gpu)
        cuda.scatter_add(target, indices, values)
        np.testing.assert_allclose(cuda.as_numpy(target), [5.0, 0.0, 5.0, 0.0])

        eye = cuda.eye(3, dtype=np.float32, like=arr_gpu)
        self.assertEqual(eye.dtype, np.float32)
        np.testing.assert_allclose(cuda.as_numpy(eye), np.eye(3, dtype=np.float32))

        rng_arr = cuda.randn(2, 3, like=arr_gpu)
        self.assertEqual(rng_arr.shape, (2, 3))
        self.assertTrue(cuda.is_gpu_array(rng_arr))

    @unittest.skipUnless(cuda.backend == "dpnp", "dpnp backend only")
    def test_dpnp_custom_sycl_queue_parity(self):
        import dpctl

        q = dpctl.SyclQueue(dpctl.select_gpu_device())
        X = np.random.default_rng(0).normal(size=(8, 4)).astype(np.float32)
        T = np.array([0, 1, 2, 0, 1, 2, 1, 0], dtype=np.int64)
        xg_raw = cp.asarray(X, sycl_queue=q)

        xn = Normalize([0.0] * 8, [1.0] * 8)(xg_raw)
        self.assertEqual(xn.sycl_queue, q)

        model = MLP((6, 3), activation=dezero.relu)
        y = model(Variable(xg_raw))
        self.assertEqual(y.data.sycl_queue, q)
        for p in model.params():
            self.assertEqual(p.data.sycl_queue, q)

        loss = dezero.softmax_cross_entropy(y, T)
        self.assertEqual(loss.data.sycl_queue, q)
        loss.backward()
        for p in model.params():
            self.assertEqual(p.grad.data.sycl_queue, q)

        AdamW(0.01).setup(model).update()
        for p in model.params():
            self.assertEqual(p.data.sycl_queue, q)

        xv = Variable(cp.asarray([1.0, 2.0, 3.0, 4.0], dtype=cp.float32, sycl_queue=q))
        yv = xv[cp.asarray([0, 2, 2], sycl_queue=q)]
        yv.backward()
        self.assertEqual(xv.grad.data.sycl_queue, q)
        np.testing.assert_allclose(cuda.as_numpy(xv.grad.data), [1.0, 0.0, 2.0, 0.0])

        q2 = dpctl.SyclQueue(dpctl.select_gpu_device())
        other = cp.asarray([1.0, 2.0], dtype=cp.float32, sycl_queue=q2)
        moved = cuda.as_gpu(other, like=xg_raw)
        self.assertEqual(moved.sycl_queue, q)

        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "dpnp_weights")
            model.save_weights(path)
            restored = MLP((6, 3), activation=dezero.relu).to_gpu()
            restored(Variable(xg_raw))  # lazy W on q; bias must follow q
            for p in restored.params():
                self.assertEqual(p.data.sycl_queue, q)
            restored.load_weights(path)
            for p in restored.params():
                self.assertEqual(p.data.sycl_queue, q)
            y_restored = restored(Variable(xg_raw))
            self.assertEqual(y_restored.data.sycl_queue, q)


class TestBackendSelection(unittest.TestCase):
    def _run_probe(self, backend_env, extra_env=None):
        env = os.environ.copy()
        env["DEZERO_GPU_BACKEND"] = backend_env
        if extra_env:
            env.update(extra_env)
        code = (
            "from dezero import cuda; "
            "print(f'{cuda.backend}|{cuda.gpu_enable}|{cuda.cupy is not None}')"
        )
        return subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_disable_gpu_via_env(self):
        for val in ("none", "cpu"):
            proc = self._run_probe(val)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "None|False|False")

    def test_invalid_backend_env_raises(self):
        proc = self._run_probe("invalid_backend")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("DEZERO_GPU_BACKEND", proc.stderr)

    def test_cupy_scatter_add_dispatch(self):
        fake_cp = mock.MagicMock()
        fake_cp.ndarray = type("FakeCuPyArray", (), {})
        target = fake_cp.ndarray()

        with (
            mock.patch.object(cuda, "backend", "cupy"),
            mock.patch.object(cuda, "gpu_enable", True),
            mock.patch.object(cuda, "cupy", fake_cp),
            mock.patch.object(cuda, "get_array_module", return_value=fake_cp),
        ):
            # CuPy 14+ path: uses xp.add.at
            cuda.scatter_add(target, [0, 1], [1.0, 2.0])
            fake_cp.add.at.assert_called_once_with(target, [0, 1], [1.0, 2.0])
            fake_cp.scatter_add.assert_not_called()

            # Older CuPy path: falls back to xp.scatter_add
            del fake_cp.add.at
            cuda.scatter_add(target, [0, 1], [1.0, 2.0])
            fake_cp.scatter_add.assert_called_once_with(target, [0, 1], [1.0, 2.0])

    @unittest.skipUnless(cuda.backend == "dpnp", "dpnp backend only")
    def test_dpnp_cpu_only_selector_disables_gpu(self):
        proc = self._run_probe("dpnp", extra_env={"ONEAPI_DEVICE_SELECTOR": "opencl:cpu"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "None|False|False")


if __name__ == "__main__":
    unittest.main()
