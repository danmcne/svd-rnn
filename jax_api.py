"""JAX backend: differentiable spectral layers for gradient training.

Functional style (params are pytrees; no framework objects) so it drops into
any JAX training loop. Import this module only if you have JAX installed:

    pip install "jax[cpu]"      # or the CUDA build

Provides:
  spectral_dense_init / spectral_dense_apply  -- a single W = U diag(sigma) V.T
  svd_rnn_init / svd_rnn_apply                -- single-layer spectral RNN
  adam                                        -- a tiny optimizer helper
  freeze_mask                                 -- zero grads on U,V to train sigma
"""
from __future__ import annotations
import jax, jax.numpy as jnp
from jax.scipy.linalg import expm as _expm
from . import _core


# ---------------------------------------------------------------- dense layer
def spectral_dense_init(key, n, m=None, sigma_init=2.0):
    m = n if m is None else m
    kU, kV = jax.random.split(key)
    return {"pU": 0.05 * jax.random.normal(kU, (n, n)),
            "pV": 0.05 * jax.random.normal(kV, (m, m)),
            "s_raw": sigma_init * jnp.ones(min(n, m))}


def spectral_matrix(params, kind="so", sigma_mode="bounded", sigma_max=1.0,
                    allow_reflection=True):
    """Build the dense W from params (differentiable)."""
    sig = _core.map_sigma(jnp, params["s_raw"], sigma_mode, sigma_max,
                          allow_reflection and kind == "so")
    return _core.build_W(jnp, _expm, params["pU"], params["pV"], sig, kind)


def spectral_dense_apply(params, x, **cfg):
    return x @ spectral_matrix(params, **cfg).T


# ------------------------------------------------------------------ SVD-RNN
def svd_rnn_init(key, n_in, n_hidden, n_out, sigma_init=2.0):
    k = jax.random.split(key, 5)
    return {"pU": 0.05 * jax.random.normal(k[0], (n_hidden, n_hidden)),
            "pV": 0.05 * jax.random.normal(k[1], (n_hidden, n_hidden)),
            "s_raw": sigma_init * jnp.ones(n_hidden),
            "W_ih": 0.1 * jax.random.normal(k[2], (n_hidden, n_in)),
            "b_h": jnp.zeros(n_hidden),
            "W_ho": 0.1 * jax.random.normal(k[3], (n_out, n_hidden)),
            "b_o": jnp.zeros(n_out)}


def svd_rnn_apply(params, X, phi=jnp.tanh, kind="so", sigma_max=1.1,
                  sigma_mode="bounded", allow_reflection=True):
    """X: (batch, T, n_in) -> outputs (batch, T, n_out).

    Uses lax.scan over time for speed. W_hh is rebuilt once per call.
    """
    sig = _core.map_sigma(jnp, params["s_raw"], sigma_mode, sigma_max,
                          allow_reflection and kind == "so")
    Whh = _core.build_W(jnp, _expm, params["pU"], params["pV"], sig, kind)

    def step(h, xt):
        h = phi(xt @ params["W_ih"].T + h @ Whh.T + params["b_h"])
        return h, h @ params["W_ho"].T + params["b_o"]

    h0 = jnp.zeros((X.shape[0], params["b_h"].shape[0]))
    _, Y = jax.lax.scan(step, h0, jnp.swapaxes(X, 0, 1))
    return jnp.swapaxes(Y, 0, 1)


# ------------------------------------------------------------------ utilities
def freeze_mask(params, train_sigma_only=True, also_freeze_readout=False):
    """A pytree of 0/1 multipliers: multiply grads by this to freeze U, V.

    With train_sigma_only=True the basis (pU, pV) is frozen and only s_raw
    (plus the readout, unless also_freeze_readout) is updated.
    """
    def m(name, leaf):
        if name in ("pU", "pV"):
            return jnp.zeros_like(leaf) if train_sigma_only else jnp.ones_like(leaf)
        if name in ("W_ih", "b_h", "W_ho", "b_o") and also_freeze_readout:
            return jnp.zeros_like(leaf)
        return jnp.ones_like(leaf)
    return {k: m(k, v) for k, v in params.items()}


def adam(loss_and_grad, params, data_iter, steps, lr=2e-3, mask=None, clip=1.0):
    """Minimal Adam loop. ``loss_and_grad`` = jax.value_and_grad(loss)(params, batch);
    ``data_iter`` yields a batch per step. Returns (params, loss_history)."""
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = []
    for t in range(1, steps + 1):
        batch = next(data_iter)
        loss, g = loss_and_grad(params, batch)
        g = jax.tree_util.tree_map(lambda z: jnp.clip(z, -clip, clip), g)
        if mask is not None:
            g = jax.tree_util.tree_map(lambda z, mm: z * mm, g, mask)
        m = jax.tree_util.tree_map(lambda mo, z: b1 * mo + (1 - b1) * z, m, g)
        v = jax.tree_util.tree_map(lambda ve, z: b2 * ve + (1 - b2) * z * z, v, g)
        mh = jax.tree_util.tree_map(lambda mo: mo / (1 - b1 ** t), m)
        vh = jax.tree_util.tree_map(lambda ve: ve / (1 - b2 ** t), v)
        params = jax.tree_util.tree_map(
            lambda p, mm, vv: p - lr * mm / (jnp.sqrt(vv) + eps), params, mh, vh)
        hist.append(float(loss))
    return params, hist
