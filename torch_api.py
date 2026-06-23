"""PyTorch backend: spectral layers as nn.Modules (drop-in, autograd).

NOTE ON TESTING: this module mirrors the math in ``_core`` and the JAX backend,
both of which are unit-tested, but it was NOT executed in the authoring
environment (no torch there). Run ``python -m spectral_svd.torch_api`` (or the
test below) to verify in yours; it is a small, conservative implementation
using only stable torch APIs (``torch.linalg.matrix_exp``).

    SpectralLinear : y = x W^T,  W = U diag(sigma) V^T
    SVDRNN         : single-layer recurrent net with a spectral recurrent matrix
"""
from __future__ import annotations
import math
try:
    import torch
    import torch.nn as nn
except Exception as e:                     # pragma: no cover
    raise ImportError("torch_api requires PyTorch: pip install torch") from e


def _skew(A):
    return 0.5 * (A - A.transpose(-1, -2))


def _orthogonal_exp(A):
    # matrix exponential of the skew part -> SO(n) (rotation, det +1)
    return torch.linalg.matrix_exp(_skew(A))


def _map_sigma(s_raw, mode, sigma_max, signed_first):
    if mode == "free":
        sig = s_raw
    elif mode == "nonneg":
        sig = torch.nn.functional.softplus(s_raw)
    elif mode == "bounded":
        sig = sigma_max * torch.sigmoid(s_raw)
    else:
        raise ValueError(mode)
    if signed_first and mode != "free":
        sign0 = torch.sign(s_raw[..., :1])
        sig = torch.cat([sign0 * sig[..., :1], sig[..., 1:]], dim=-1)
    return sig


class SpectralLinear(nn.Module):
    """Linear map W = U diag(sigma) V^T with U, V in SO(n) (rotations).

    sigma_mode="bounded" with sigma_max~1 keeps W near-orthogonal (well
    conditioned, stable). allow_reflection lets the leading singular value be
    negative so a rotation-only basis can still reach det(W) < 0.
    """

    def __init__(self, n, m=None, sigma_mode="bounded", sigma_max=1.0,
                 allow_reflection=True, sigma_init=2.0):
        super().__init__()
        m = n if m is None else m
        self.n, self.m, self.k = n, m, min(n, m)
        self.sigma_mode, self.sigma_max = sigma_mode, sigma_max
        self.allow_reflection = allow_reflection
        self.pU = nn.Parameter(0.05 * torch.randn(n, n))
        self.pV = nn.Parameter(0.05 * torch.randn(m, m))
        self.s_raw = nn.Parameter(sigma_init * torch.ones(self.k))

    def sigma(self):
        return _map_sigma(self.s_raw, self.sigma_mode, self.sigma_max,
                          self.allow_reflection)

    def weight(self):
        U = _orthogonal_exp(self.pU)[:, :self.k]
        V = _orthogonal_exp(self.pV)[:, :self.k]
        return (U * self.sigma()) @ V.transpose(-1, -2)

    def spectral_radius_bound(self):
        return float(self.sigma().abs().max())

    def forward(self, x):
        return x @ self.weight().t()

    def freeze_basis(self, frozen=True):
        """Train only sigma: freeze U, V (the adapter / transfer pattern)."""
        self.pU.requires_grad_(not frozen)
        self.pV.requires_grad_(not frozen)
        return self


class SVDRNN(nn.Module):
    """Single-layer recurrent net: h <- phi(W_hh h + W_ih x + b); y = W_ho h + b_o.

    W_hh is a SpectralLinear, so stability is controlled by its singular values.
    forward(X): X is (batch, T, n_in) -> (batch, T, n_out).
    """

    def __init__(self, n_in, n_hidden, n_out, phi=torch.tanh,
                 sigma_max=1.1, sigma_mode="bounded"):
        super().__init__()
        self.phi = phi
        self.n_hidden = n_hidden
        self.W_hh = SpectralLinear(n_hidden, sigma_mode=sigma_mode, sigma_max=sigma_max)
        self.W_ih = nn.Linear(n_in, n_hidden, bias=True)
        self.W_ho = nn.Linear(n_hidden, n_out, bias=True)
        nn.init.normal_(self.W_ih.weight, std=0.1)
        nn.init.normal_(self.W_ho.weight, std=0.1)

    def forward(self, X, h0=None):
        B, T, _ = X.shape
        Whh = self.W_hh.weight()                       # built once per call
        h = X.new_zeros(B, self.n_hidden) if h0 is None else h0
        ys = []
        for t in range(T):
            # bias is carried by W_ih (an nn.Linear); W_hh has no separate bias
            h = self.phi(self.W_ih(X[:, t]) + h @ Whh.t())
            ys.append(self.W_ho(h))
        return torch.stack(ys, dim=1)

    def stability_margin(self):
        return self.W_hh.spectral_radius_bound()

    def freeze_basis(self, frozen=True, freeze_readout=False):
        self.W_hh.freeze_basis(frozen)
        for p in list(self.W_ih.parameters()) + list(self.W_ho.parameters()):
            p.requires_grad_(not freeze_readout)
        return self


def _selftest():                                       # pragma: no cover
    torch.manual_seed(0)
    lin = SpectralLinear(6, sigma_max=1.0)
    W = lin.weight()
    print("SpectralLinear opnorm", float(torch.linalg.matrix_norm(W, 2)),
          "bound", lin.spectral_radius_bound())
    net = SVDRNN(1, 16, 1)
    X = torch.randn(8, 10, 1); Y = (X.roll(1, dims=1)); Y[:, 0] = 0
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    for _ in range(300):
        opt.zero_grad()
        loss = ((net(X) - Y) ** 2).mean(); loss.backward(); opt.step()
    print("SVDRNN delay-task loss", float(loss), "stability", net.stability_margin())


if __name__ == "__main__":                             # pragma: no cover
    _selftest()
