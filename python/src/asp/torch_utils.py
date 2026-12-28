"""Optional CPU PyTorch scalar-regression adapter; torch is loaded on demand."""
import numpy as np


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is optional: run pip install torch, or install './python[torch]' from a checkout") from exc
    return torch


def train_torch_model(model, X_train, y_train, epochs=100, lr=0.001, batch_size=32, verbose=False, seed=0):
    """Fit with CPU float32 Adam/MSE. Set torch seed before model construction.

    This seed controls training/minibatch order in a forked CPU RNG context.
    Outputs must have shape (n,) or (n, 1), including singleton minibatches.
    """
    torch = _torch()
    for name, value in (("epochs", epochs), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    x, y = np.asarray(X_train, dtype=np.float32), np.asarray(y_train, dtype=np.float32)
    if x.ndim != 2 or y.ndim != 1 or not len(x) or not x.shape[1] or len(x) != len(y):
        raise ValueError("expected a nonempty feature matrix and aligned 1-D response")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("training data must be finite")
    model = model.to(device="cpu", dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        dataset = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        model.train()
        for epoch in range(epochs):
            total = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = model(xb)
                if pred.shape not in (yb.shape, (len(yb), 1)):
                    raise ValueError("model must produce shape (n,) or (n, 1)")
                loss = torch.nn.functional.mse_loss(pred.reshape(-1), yb)
                if not torch.isfinite(loss):
                    raise ValueError("training loss is non-finite")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(yb)
            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch}, loss={total / len(y):.6g}")
    return model


def predict_torch_model(model, X):
    """Return 1-D predictions and restore the model's original training mode."""
    torch = _torch()
    x = np.asarray(X, dtype=np.float32)
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("X must be a nonempty finite matrix")
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            param = next(model.parameters(), None)
            device = param.device if param is not None else "cpu"
            dtype = param.dtype if param is not None else torch.float32
            pred = model(torch.as_tensor(x, device=device, dtype=dtype))
            if pred.shape not in ((len(x),), (len(x), 1)):
                raise ValueError("model must produce shape (n,) or (n, 1)")
            result = pred.reshape(-1).detach().cpu().numpy()
            if not np.isfinite(result).all():
                raise ValueError("predictions must be finite")
            return result
    finally:
        model.train(was_training)
