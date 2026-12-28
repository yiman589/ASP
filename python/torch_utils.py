"""Prototype import shim; install ./python before importing."""
from asp.torch_utils import predict_torch_model, train_torch_model

__all__ = ["predict_torch_model", "train_torch_model"]
