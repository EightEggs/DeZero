if __package__ is None:
    import sys
    from os import path

    sys.path.append(path.dirname(path.dirname(path.abspath(__file__))))

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import dezero
from dezero import Config, Parameter, Variable, cuda, utils
from dezero import dropout, no_grad, test_mode, using_config
from dezero import core
from dezero.core import clip as dz_clip
from dezero.core import max as dz_max
from dezero.core import min as dz_min
from dezero.datasets import DataLoader, Spiral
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
from dezero.transforms import (
    Compose,
    Flatten,
    Normalize,
    RandomHorizontalFlip,
    ToArray,
    ToPIL,
)
class GradientCheckMixin:
    def check_grads(self, fn, *arrays, eps=1e-4, rtol=1e-4, atol=1e-5):
        """Compare autograd with central finite differences."""
        bases = [np.array(a, dtype=np.float64, copy=True) for a in arrays]
        variables = [Variable(a.copy()) for a in bases]
        out = fn(*variables)
        if out.data.ndim != 0:
            out = out.sum()
        out.backward()

        for base, var in zip(bases, variables):
            analytic = var.grad.data.copy()
            numeric = np.zeros_like(base)
            it = np.nditer(base, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                old = base[idx]
                base[idx] = old + eps
                y1 = fn(*[Variable(a.copy()) for a in bases])
                l1 = float(np.sum(y1.data))
                base[idx] = old - eps
                y2 = fn(*[Variable(a.copy()) for a in bases])
                l2 = float(np.sum(y2.data))
                base[idx] = old
                numeric[idx] = (l1 - l2) / (2 * eps)
                it.iternext()
            np.testing.assert_allclose(
                analytic, numeric, rtol=rtol, atol=atol,
                err_msg=f"gradient mismatch for {fn}",
            )


class TestVariable(unittest.TestCase):
    def test_init_properties_and_repr(self):
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        x = Variable(data, name="x")
        self.assertIs(x.data, data)
        self.assertEqual(x.shape, (2, 2))
        self.assertEqual(x.ndim, 2)
        self.assertEqual(x.size, 4)
        self.assertEqual(len(x), 2)
        self.assertEqual(x.dtype, np.float64)
        self.assertEqual(x.name, "x")
        self.assertIn("Variable(", repr(x))

        scalar = Variable(3.0)
        self.assertIsInstance(scalar.data, np.ndarray)
        self.assertEqual(scalar.shape, ())

        empty = Variable(None)
        self.assertIsNone(empty.data)
        self.assertEqual(repr(empty), "Variable(None)")

    def test_invalid_data_or_name(self):
        with self.assertRaises(TypeError):
            Variable("not an array")
        with self.assertRaises(TypeError):
            Variable([1.0, 2.0])
        with self.assertRaises(TypeError):
            Variable(np.array(1.0), name=123)

    def test_to_cpu_returns_self(self):
        x = Variable(np.array([1.0, 2.0]))
        self.assertIs(x.to_cpu(), x)
        self.assertIsInstance(x.data, np.ndarray)

    def test_backward_without_creator_raises(self):
        with self.assertRaises(RuntimeError):
            Variable(np.array([1.0])).backward()

    def test_backward_with_none_data_raises(self):
        with self.assertRaises(RuntimeError):
            Variable(None).backward()

    def test_no_grad_context_restores_previous_value(self):
        self.assertTrue(Config.enable_backprop)
        with no_grad():
            self.assertFalse(Config.enable_backprop)
            with self.assertRaises(RuntimeError):
                Variable(np.array(1.0)).backward()
        self.assertTrue(Config.enable_backprop)

        old = Config.enable_backprop
        Config.enable_backprop = False
        try:
            with no_grad():
                self.assertFalse(Config.enable_backprop)
            self.assertFalse(Config.enable_backprop)
        finally:
            Config.enable_backprop = old

    def test_gradient_accumulation_and_cleargrad(self):
        x = Variable(np.array(2.0))
        y = x * x
        y.backward()
        self.assertEqual(float(x.grad.data), 4.0)
        y2 = x * 3.0
        y2.backward()
        self.assertEqual(float(x.grad.data), 7.0)
        x.cleargrad()
        self.assertIsNone(x.grad)


class TestFunctions(GradientCheckMixin, unittest.TestCase):
    def setUp(self):
        self.data = np.array(
            [[-1.5, 0.3, 2.0], [0.7, -0.2, 1.1]], dtype=np.float64
        )

    def test_unary_functions(self):
        data = self.data
        positive = np.abs(data) + 0.2
        cases = [
            (core.exp, data),
            (dezero.sin, data),
            (dezero.cos, data),
            (dezero.tan, data * 0.4),
            (dezero.tanh, data),
            (dezero.sigmoid, data),
            (dezero.relu, data),
            (core.log, positive),
            (lambda x: -x, data),
            (lambda x: x ** 2, positive),
            (lambda x: 2.0 ** x, data),
            (lambda x: x / 2.0, data),
            (lambda x: 2.0 / (x + 3.0), data),
            (lambda x: x - 1.0, data),
            (lambda x: 1.0 - x, data),
            (lambda x: 1.0 + x, data),
            (lambda x: 3.0 * x, data),
            (lambda x: dezero.sin(x) * dezero.cos(x), data),
        ]
        for fn, arr in cases:
            self.check_grads(fn, arr)

    def test_softmax_and_log_softmax(self):
        weights = np.array(
            [[0.2, -0.3, 0.5], [0.1, 0.4, -0.2]], dtype=np.float64
        )
        self.check_grads(
            lambda x: (dezero.softmax(x) * weights).sum(), self.data
        )
        self.check_grads(
            lambda x: (dezero.log_softmax(x) * weights).sum(), self.data
        )
        np.testing.assert_allclose(
            dezero.softmax(self.data).data.sum(axis=-1), np.ones(2)
        )
        np.testing.assert_allclose(
            np.exp(dezero.log_softmax(self.data).data).sum(axis=-1), np.ones(2)
        )

    def test_binary_broadcast_and_matmul(self):
        a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        b = np.array([[0.5], [2.0]])
        for fn in (
            lambda x, y: x + y,
            lambda x, y: x - y,
            lambda x, y: x * y,
            lambda x, y: x / y,
        ):
            self.check_grads(fn, a, b)

        w = np.array([[1.0, -1.0], [2.0, 0.5], [0.0, 3.0]])
        self.check_grads(dezero.matmul, a, w)
        self.check_grads(core.linear, a, w)

    def test_shape_operations(self):
        self.check_grads(lambda x: x.reshape((3, 2)), self.data)
        self.check_grads(lambda x: x.transpose(), self.data)
        self.check_grads(lambda x: x.T, self.data)
        self.check_grads(lambda x: x.sum(), self.data)
        self.check_grads(lambda x: x.sum(axis=0), self.data)
        self.check_grads(lambda x: x.sum(axis=1, keepdims=True), self.data)
        self.check_grads(lambda x: dezero.sum_to(x, (1, 3)), self.data)
        self.check_grads(
            lambda x: dezero.broadcast_to(x, (2, 2, 3)),
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        )

    def test_max_min_clip(self):
        data = np.array(
            [[-1.2, 0.4, 2.1], [0.8, -0.3, 1.4]], dtype=np.float64
        )
        for fn in (
            lambda x: dz_max(x),
            lambda x: dz_max(x, axis=1),
            lambda x: dz_max(x, axis=-1),
            lambda x: dz_max(x, axis=(0, 1)),
            lambda x: dz_max(x, axis=-1, keepdims=True),
            lambda x: dz_min(x, axis=1),
            lambda x: dz_min(x, axis=-1),
        ):
            self.check_grads(fn, data)
        self.check_grads(lambda x: dz_clip(x, -1.0, 1.0), self.data)
        self.check_grads(lambda x: dz_clip(x, 0.0, None), self.data)

        # equal values split the gradient evenly
        x = Variable(np.array([1.0, 1.0, 0.0]))
        y = dz_max(x)
        y.backward()
        np.testing.assert_allclose(x.grad.data, [0.5, 0.5, 0.0])

    def test_getitem(self):
        self.check_grads(lambda x: x[0], self.data)
        self.check_grads(lambda x: x[:, 1], self.data)
        self.check_grads(lambda x: x[[0, 1, 0]], self.data)
        self.check_grads(lambda x: x[:, [2, 0]], self.data)

        x = Variable(self.data)
        y = x[x.data > 0]
        y.backward()
        np.testing.assert_allclose(
            x.grad.data, (self.data > 0).astype(np.float64)
        )

    def test_losses(self):
        fa = np.array(
            [[1.0, 2.0, 0.5], [-1.0, 0.3, 1.5]], dtype=np.float64
        )
        fb = np.array(
            [[0.5, 1.0, 0.0], [0.2, -0.3, 0.9]], dtype=np.float64
        )
        self.check_grads(dezero.mean_squared_error, fa, fb)
        t = np.array([0, 2])
        self.check_grads(lambda x: dezero.softmax_cross_entropy(x, t), fa)

        y = dezero.softmax_cross_entropy(Variable(fa), t)
        p = np.exp(fa - fa.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        expected = -np.mean(np.log(p[np.arange(2), t]))
        np.testing.assert_allclose(y.data, expected)


class TestLayersAndWeights(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.X = self.rng.normal(size=(6, 4)).astype(np.float32)

    def make_model(self):
        model = MLP((8, 3), activation=dezero.relu)
        model(Variable(self.X))
        return model

    def test_linear_shapes_defaults_and_grads(self):
        lin = Linear(5, in_size=3)
        self.assertEqual(lin.W.shape, (3, 5))
        self.assertEqual(lin.b.shape, (5,))
        self.assertEqual(lin.W.dtype, np.float32)
        self.assertEqual(lin.b.dtype, np.float32)
        self.assertEqual(len(list(lin.params())), 2)

        x = Variable(np.ones((2, 3), dtype=np.float32))
        y = lin(x)
        self.assertEqual(y.shape, (2, 5))
        self.assertEqual(y.dtype, np.float32)
        y.sum().backward()
        self.assertEqual(lin.W.grad.shape, lin.W.shape)
        self.assertEqual(lin.b.grad.shape, lin.b.shape)
        self.assertIs(lin.to_cpu(), lin)

        nobias = Linear(5, in_size=3, nobias=True)
        self.assertIsNone(nobias.b)
        self.assertEqual(len(list(nobias.params())), 1)

    def test_lazy_linear_initialization(self):
        lin = Linear(5)
        self.assertIsNone(lin.W.data)
        y = lin(Variable(self.X))
        self.assertEqual(lin.in_size, 4)
        self.assertEqual(lin.W.shape, (4, 5))
        self.assertEqual(y.shape, (6, 5))

    def test_layer_accepts_raw_numpy_input(self):
        model = self.make_model()
        y_var = model(Variable(self.X))
        y_raw = model(self.X)
        self.assertIsInstance(y_raw, Variable)
        np.testing.assert_allclose(
            y_raw.data, y_var.data, rtol=1e-5, atol=1e-6
        )

    def test_mlp_forward_and_parameter_names(self):
        model = self.make_model()
        y = model(Variable(self.X))
        self.assertEqual(y.shape, (6, 3))
        params = {}
        model._flatten_params(params)
        self.assertEqual(
            set(params), {"l0/W", "l0/b", "l1/W", "l1/b"}
        )
        self.assertTrue(
            all(p.dtype == np.float32 for p in model.params())
        )

    def test_save_and_load_weights(self):
        model = self.make_model()
        ref = model(Variable(self.X)).data.copy()

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # explicit path without .npz, compressed
            path = td_path / "weights"
            model.save_weights(path)
            self.assertTrue((td_path / "weights.npz").is_file())
            self.assertTrue(
                all(isinstance(p.data, np.ndarray) for p in model.params())
            )

            restored = MLP((8, 3), activation=dezero.relu)
            restored.load_weights(path)
            np.testing.assert_allclose(
                restored(Variable(self.X)).data, ref,
                rtol=1e-5, atol=1e-6,
            )

            # uncompressed
            plain = td_path / "plain.npz"
            model.save_weights(plain, compress=False)
            restored2 = MLP((8, 3), activation=dezero.relu)
            restored2.load_weights(plain)
            np.testing.assert_allclose(
                restored2(Variable(self.X)).data, ref,
                rtol=1e-5, atol=1e-6,
            )

            # bare file name and default path -> dezero/.tmp (patched here)
            with mock.patch("dezero.layers.CACHE_DIR", td_path):
                model.save_weights("bare")
                self.assertTrue((td_path / "bare.npz").is_file())
                restored3 = MLP((8, 3), activation=dezero.relu)
                restored3.load_weights("bare")
                np.testing.assert_allclose(
                    restored3(Variable(self.X)).data, ref,
                    rtol=1e-5, atol=1e-6,
                )
                model.save_weights()
                self.assertTrue((td_path / "model.npz").is_file())
                restored4 = MLP((8, 3), activation=dezero.relu)
                restored4.load_weights()
                np.testing.assert_allclose(
                    restored4(Variable(self.X)).data, ref,
                    rtol=1e-5, atol=1e-6,
                )

            # load clears stale gradients
            for p in model.params():
                p.grad = Variable(np.ones_like(p.data))
            model.load_weights(path)
            self.assertTrue(all(p.grad is None for p in model.params()))

    def test_load_weights_strict_and_shape_errors(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            full = td_path / "full.npz"
            model.save_weights(full)

            with np.load(full, allow_pickle=False) as npz:
                keys = npz.files
                arrays = {k: npz[k] for k in keys}

            subset = td_path / "subset.npz"
            np.savez(subset, **{keys[0]: arrays[keys[0]]})
            with self.assertRaises(ValueError):
                model.load_weights(subset, strict=True)
            model.load_weights(subset, strict=False)

            extra = td_path / "extra.npz"
            with_extra = dict(arrays)
            with_extra["extra/key"] = np.zeros(1, dtype=np.float32)
            np.savez(extra, **with_extra)
            with self.assertRaises(ValueError):
                model.load_weights(extra, strict=True)
            model.load_weights(extra, strict=False)

            bad_shape = td_path / "bad_shape.npz"
            bad = dict(arrays)
            bad["l0/W"] = np.zeros((1, 1), dtype=np.float32)
            np.savez(bad_shape, **bad)
            with self.assertRaises(ValueError):
                model.load_weights(bad_shape, strict=False)

            with self.assertRaises(FileNotFoundError):
                model.load_weights(td_path / "missing")

            fresh = MLP((8, 3), activation=dezero.relu)
            with self.assertRaises(ValueError):
                fresh.save_weights(td_path / "fresh")


class TestOptimizers(unittest.TestCase):
    def test_optimizer_update_rules(self):
        init = np.array([[1.0, -2.0], [0.5, 3.0]], dtype=np.float32)
        grad = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)

        p = Parameter(init.copy())
        p.grad = Variable(grad.copy())
        SGD(lr=0.1).update_one(p)
        np.testing.assert_allclose(p.data, init - 0.1 * grad, rtol=1e-6, atol=1e-6)

        for Opt in (
            MomentumSGD, AdaGrad, RMSprop, AdaDelta, Adam, AdamW,
        ):
            p = Parameter(init.copy())
            p.grad = Variable(grad.copy())
            opt = Opt()
            opt.update_one(p)
            self.assertEqual(p.data.dtype, np.float32)
            self.assertFalse(np.allclose(p.data, init))
            self.assertTrue(np.all(np.isfinite(p.data)))

    def test_setup_update_and_hooks(self):
        with self.assertRaises(RuntimeError):
            SGD().update()
        with self.assertRaises(TypeError):
            SGD().setup(object())
        with self.assertRaises(TypeError):
            SGD().add_hook(123)

        p = Parameter(np.array([1.0, 2.0], dtype=np.float32))
        model = mock.Mock()
        model.params.return_value = [p]
        opt = SGD(lr=0.1)
        self.assertIs(opt.setup(model), opt)
        seen = []
        self.assertIs(opt.add_hook(seen.append), opt)
        p.grad = Variable(np.ones_like(p.data))
        opt.update()
        self.assertEqual(seen, [[p]])
        np.testing.assert_allclose(p.data, [0.9, 1.9], rtol=1e-6, atol=1e-6)

    def test_training_reduces_loss(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(64, 4)).astype(np.float32)
        T = rng.integers(0, 3, size=64)
        np.random.seed(0)
        model = MLP((16, 3), activation=dezero.relu)
        opt = AdamW(alpha=0.01).setup(model)
        losses = []
        for _ in range(30):
            y = model(Variable(X))
            loss = dezero.softmax_cross_entropy(y, T)
            model.cleargrads()
            loss.backward()
            opt.update()
            losses.append(float(loss.data))
        self.assertLess(losses[-1], losses[0])


class TestDataAndTransforms(unittest.TestCase):
    def test_spiral_is_deterministic_float32(self):
        a = Spiral(train=True)
        b = Spiral(train=True)
        self.assertEqual(a.data.shape, (300, 2))
        self.assertEqual(a.data.dtype, np.float32)
        self.assertEqual(a.label.shape, (300,))
        np.testing.assert_array_equal(a.data, b.data)
        np.testing.assert_array_equal(a.label, b.label)
        self.assertEqual(set(np.asarray(a.label).tolist()), {0, 1, 2})

    def test_dataloader_cpu(self):
        ds = Spiral(train=True)
        loader = DataLoader(ds, batch_size=32, shuffle=False)
        self.assertEqual(len(loader), 10)
        batches = list(loader)
        self.assertEqual(len(batches), 10)
        x0, t0 = batches[0]
        self.assertIsInstance(x0, np.ndarray)
        self.assertIsInstance(t0, np.ndarray)
        self.assertEqual(x0.shape, (32, 2))
        self.assertEqual(t0.shape, (32,))
        np.testing.assert_allclose(x0, ds.data[:32])
        np.testing.assert_array_equal(t0, ds.label[:32])
        self.assertEqual(batches[-1][0].shape, (12, 2))
        with self.assertRaises(StopIteration):
            next(loader)
        # __iter__ resets the loader
        x_again, _ = next(iter(loader))
        np.testing.assert_allclose(x_again, x0)

        with self.assertRaises(ValueError):
            DataLoader(ds, batch_size=0)

    def test_normalize_and_flatten(self):
        arr = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
        out = Normalize(2.0, 4.0)(arr)
        np.testing.assert_allclose(out, (arr - 2.0) / 4.0)
        out = Normalize([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])(arr)
        mean = np.array([1.0, 2.0, 3.0]).reshape(3, 1, 1)
        np.testing.assert_allclose(out, (arr - mean) / 2.0)
        self.assertEqual(out.shape, arr.shape)
        self.assertEqual(Flatten()(arr).shape, (24,))
        composed = Compose([Flatten(), Normalize(0.0, 1.0)])(arr)
        self.assertEqual(composed.shape, (24,))

    def test_pil_transforms(self):
        raw = np.arange(3 * 2 * 4, dtype=np.uint8).reshape(3, 2, 4)
        img = ToPIL()(raw)
        self.assertEqual(img.size, (4, 2))
        back = ToArray()(img)
        self.assertEqual(back.shape, (3, 2, 4))
        self.assertEqual(back.dtype, np.float32)
        np.testing.assert_allclose(back, raw.astype(np.float32))

        flipped = RandomHorizontalFlip(p=1.0)(raw)
        np.testing.assert_array_equal(flipped, raw[..., ::-1])
        np.testing.assert_array_equal(
            RandomHorizontalFlip(p=0.0)(raw), raw
        )
        with self.assertRaises(ValueError):
            RandomHorizontalFlip(p=1.5)
        with self.assertRaises(TypeError):
            ToArray()(123)


class TestUtils(unittest.TestCase):
    def test_sum_to_and_reshape_sum_backward(self):
        x = np.ones((2, 3, 4))
        y = utils.sum_to(x, (1, 3, 1))
        np.testing.assert_allclose(y, np.full((1, 3, 1), 8.0))

        gy = np.ones((2, 4))
        reshaped = utils.reshape_sum_backward(gy, (2, 3, 4), axis=1)
        self.assertEqual(reshaped.shape, (2, 1, 4))
        reshaped = utils.reshape_sum_backward(
            np.array(1.0), (2, 3, 4), axis=None
        )
        self.assertEqual(reshaped.shape, (1, 1, 1))

    def test_max_backward_shape(self):
        x = Variable(np.zeros((2, 3, 4)))
        self.assertEqual(utils.max_backward_shape(x, axis=-1), [2, 3, 1])
        self.assertEqual(
            utils.max_backward_shape(x, axis=(0, 2)), [1, 3, 1]
        )
        self.assertEqual(utils.max_backward_shape(x, axis=None), [1, 1, 1])
        with self.assertRaises(ValueError):
            utils.max_backward_shape(x, axis=3)

    def test_pair_and_accuracy(self):
        self.assertEqual(utils.pair(3), (3, 3))
        self.assertEqual(utils.pair((2, 5)), (2, 5))
        with self.assertRaises(ValueError):
            utils.pair((1, 2, 3))
        with self.assertRaises(ValueError):
            utils.pair(1.5)

        y = Variable(np.array([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]]))
        t = Variable(np.array([1, 1]))
        self.assertAlmostEqual(float(utils.accuracy(y, t)), 0.5)

    def test_dot_graph_and_plot(self):
        x = Variable(np.array(2.0), name="x")
        y = dezero.sin(x)
        dot = utils.get_dot_graph(y, verbose=True)
        self.assertIn("digraph", dot)
        self.assertIn("Sin", dot)
        self.assertIn("sin", dot.lower())

        if shutil.which("dot") is None:
            self.skipTest("Graphviz dot is not installed")
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "graph.png")
            utils.plot_dot_graph(y, filename=out)
            self.assertTrue(os.path.isfile(out))
            self.assertGreater(os.path.getsize(out), 0)


class TestDropoutAndTrainMode(unittest.TestCase):
    def test_using_config_and_test_mode_restore(self):
        self.assertTrue(Config.train)
        with test_mode():
            self.assertFalse(Config.train)
            with test_mode():
                self.assertFalse(Config.train)
            self.assertFalse(Config.train)
        self.assertTrue(Config.train)

        with using_config("train", False):
            self.assertFalse(Config.train)
        self.assertTrue(Config.train)

        old = Config.train
        Config.train = False
        try:
            with using_config("train", True):
                self.assertTrue(Config.train)
            self.assertFalse(Config.train)
        finally:
            Config.train = old

    def test_no_grad_disables_backprop_and_restores(self):
        x = Variable(np.array(2.0))
        with no_grad():
            self.assertFalse(Config.enable_backprop)
            y = x * 3.0
            with self.assertRaises(RuntimeError):
                y.backward()
        self.assertTrue(Config.enable_backprop)

    def test_dropout_forward_and_backward(self):
        ratio = 0.25
        scale = 1.0 / (1.0 - ratio)
        np.random.seed(123)
        x = Variable(np.ones(10000, dtype=np.float32))
        y = dropout(x, ratio)
        np.random.seed(123)
        expected_mask = np.random.rand(10000) > ratio
        expected = expected_mask.astype(np.float32) * scale

        self.assertEqual(y.dtype, np.float32)
        np.testing.assert_allclose(y.data, expected)
        y.sum().backward()
        self.assertEqual(x.grad.data.dtype, np.float32)
        np.testing.assert_allclose(x.grad.data, expected)

    def test_dropout_test_mode_is_identity(self):
        x = Variable(np.ones((4, 3), dtype=np.float32))
        with test_mode():
            y = dropout(x, 0.5)
            self.assertIs(y, x)
            np.testing.assert_array_equal(y.data, x.data)

            raw = np.ones(5, dtype=np.float32)
            y_raw = dropout(raw, 0.5)
            self.assertIsInstance(y_raw, Variable)
            self.assertIsNone(y_raw.creator)
            np.testing.assert_array_equal(y_raw.data, raw)

    def test_dropout_invalid_ratio(self):
        x = np.ones(3, dtype=np.float32)
        for ratio in (-0.1, 1.0, 1.5):
            with self.assertRaises(ValueError):
                dropout(x, ratio)


class TestCudaCpuHelpers(unittest.TestCase):
    def test_get_array_module_numpy(self):
        self.assertIs(cuda.get_array_module(np.array([1.0])), np)
        self.assertIs(cuda.get_array_module(Variable(np.array([1.0]))), np)

    def test_as_numpy(self):
        arr = np.array([1.0, 2.0])
        self.assertIs(cuda.as_numpy(arr), arr)
        self.assertIsNone(cuda.as_numpy(None))
        np.testing.assert_allclose(cuda.as_numpy(3.0), np.array(3.0))


if __name__ == "__main__":
    unittest.main()
