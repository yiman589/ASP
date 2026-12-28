"""Optional adapter tests: singleton minibatches, output shapes, and RNG isolation."""
import importlib.util
import unittest
import numpy as np
from asp.torch_utils import predict_torch_model, train_torch_model


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "optional torch dependency is not installed")
class TorchTests(unittest.TestCase):
    def test_singleton_batches_and_rng(self):
        import torch
        torch.manual_seed(17)
        model = torch.nn.Linear(1, 1)
        state = torch.random.get_rng_state().clone()
        x = np.array([[0.], [1.], [2.]], dtype=np.float32)
        y = np.array([1., 3., 5.], dtype=np.float32)
        initial = np.mean((predict_torch_model(model, x) - y) ** 2)
        fitted = train_torch_model(model, x, y, epochs=100, batch_size=2, lr=0.05)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(predict_torch_model(fitted, x[:1]).shape, (1,))
        self.assertLess(np.mean((predict_torch_model(fitted, x) - y) ** 2), initial / 10)
        self.assertTrue(fitted.training)
        fitted.eval()
        predict_torch_model(fitted, x)
        self.assertFalse(fitted.training)

    def test_bad_shapes_and_parameters(self):
        import torch
        model = torch.nn.Linear(1, 2)
        with self.assertRaises(ValueError):
            predict_torch_model(model, [[1.]])
        with self.assertRaises(ValueError):
            train_torch_model(model, [[1.]], [1.], epochs=1)
        with self.assertRaises(ValueError):
            train_torch_model(torch.nn.Linear(1, 1), [[1.]], [1.], epochs=0)
