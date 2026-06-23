"""spectral_svd -- learning in SVD coordinates.

Represent a linear map as W = U diag(sigma) V^T and learn it through that
spectral structure: keep U, V orthogonal, control sigma for stability, and
adapt to new tasks by retuning sigma alone.

Backends (import what you have):
  spectral_svd.numpy_api / numpy_rnn  -- dependency-light; inference, control,
                                         and gradient-free (DE / CMA-ES) training
  spectral_svd.jax_api                -- differentiable layers for JAX training
  spectral_svd.torch_api              -- nn.Module layers for PyTorch

The NumPy core is always importable. The JAX/Torch backends are imported lazily
so the package has no hard dependency on either.
"""
from .numpy_api import SpectralMatrix
from .numpy_rnn import SVDRNN

__version__ = "0.1.0"
__all__ = ["SpectralMatrix", "SVDRNN", "jax_api", "torch_api"]


def __getattr__(name):           # lazy backend import (PEP 562)
    import importlib
    if name in ("jax_api", "torch_api"):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
