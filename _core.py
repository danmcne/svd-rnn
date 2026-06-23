"""Backend-agnostic math for the spectral (SVD) parameterization.

A linear map W is represented as

        W = U @ diag(sigma) @ V.T

where U, V are orthogonal and sigma >= 0 are the singular values. Instead of
storing W's entries, we store *unconstrained* parameters and map them onto the
orthogonal group, so any optimizer (gradient, DE, CMA-ES, ...) can move freely
in R^k while W stays well-conditioned by construction.

Two orthogonal parameterizations (the rotations-vs-reflections distinction that
matters in practice -- see the README):

  * "so": Q = expm(skew(A))           -> det(Q) = +1, the rotation component
                                          SO(n). Cheap, smooth, but cannot reach
                                          orientation-reversing maps on its own.
  * "o" : Q = product of Householder   -> reaches the full orthogonal group O(n)
          reflections                     including det(Q) = -1.

These functions are written against a pluggable array module ``xp`` (numpy or
jax.numpy) and an ``expm`` callable, so the same code backs both the
dependency-light NumPy API and the differentiable JAX API.
"""
from __future__ import annotations


def skew(xp, A):
    """Skew-symmetric part of A:  (A - A.T) / 2.  Its exponential is orthogonal."""
    return 0.5 * (A - _T(xp, A))


def _T(xp, A):
    return xp.swapaxes(A, -1, -2)


def orthogonal_exp(xp, expm, A):
    """Map an unconstrained n x n matrix to SO(n) via the matrix exponential.

    expm(skew(A)) is always orthogonal with determinant +1 (a pure rotation).
    """
    return expm(skew(xp, A))


def householder_product(xp, Vs):
    """Map k reflection vectors (k, n) to an orthogonal matrix in O(n).

    Q = H_1 @ H_2 @ ... @ H_k, with H_i = I - 2 v_i v_i^T / (v_i^T v_i) a
    reflection. det(Q) = (-1)^k, so an *odd* k reaches the det = -1 component
    (a genuine reflection); with k = n any orthogonal matrix is representable.
    """
    k, n = Vs.shape
    Q = xp.eye(n)
    for i in range(k):
        v = Vs[i]
        v = v / (xp.linalg.norm(v) + 1e-12)
        # Q <- Q (I - 2 v v^T)
        Q = Q - 2.0 * xp.outer(Q @ v, v)
    return Q


def map_sigma(xp, s_raw, mode, sigma_max, signed_first):
    """Turn unconstrained s_raw into singular values under a chosen regime.

    mode:
      "free"    : sigma = s_raw            (can be negative; not a strict SVD)
      "nonneg"  : sigma = softplus(s_raw)  (>= 0, the proper SVD constraint)
      "bounded" : sigma = sigma_max * sigmoid(s_raw)  (in (0, sigma_max);
                  use sigma_max ~ 1 to keep W near-orthogonal -> stable RNNs)

    signed_first: if True, the first singular value keeps the sign of s_raw[0].
      This is exactly one reflection folded into U and lets an SO(n)
      parameterization represent det(W) < 0 maps (see README, "reflections").
    """
    if mode == "free":
        sig = s_raw
    elif mode == "nonneg":
        sig = _softplus(xp, s_raw)
    elif mode == "bounded":
        sig = sigma_max * _sigmoid(xp, s_raw)
    else:
        raise ValueError(f"unknown sigma mode: {mode!r}")
    if signed_first and mode != "free":
        # restore the sign of the leading singular value (reflection capacity)
        sign0 = xp.sign(s_raw[..., :1])
        sig = xp.concatenate([sign0 * sig[..., :1], sig[..., 1:]], axis=-1)
    return sig


def build_W(xp, expm, pU, pV, sigma, kind):
    """Assemble W = U diag(sigma) V.T from raw basis params and singular values.

    pU, pV : unconstrained params for U and V.
             kind "so" -> n x n matrices fed to expm; "o" -> (k, n) Householder
             vectors.
    sigma  : already-mapped singular values (length min(n, m)).
    """
    if kind == "so":
        U = orthogonal_exp(xp, expm, pU)
        V = orthogonal_exp(xp, expm, pV)
    elif kind == "o":
        U = householder_product(xp, pU)
        V = householder_product(xp, pV)
    elif kind == "raw":
        # pU, pV are already orthogonal matrices, used as-is (exact warm start).
        # Note: under unconstrained gradient steps a "raw" basis will drift off
        # the orthogonal group -- freeze it, re-orthogonalize, or use so/o.
        U, V = pU, pV
    else:
        raise ValueError(f"unknown kind: {kind!r}")
    # (U * sigma) scales the columns of U == U @ diag(sigma); then @ V.T
    return (U[..., :sigma.shape[-1]] * sigma) @ _T(xp, V[..., :sigma.shape[-1]])


def _softplus(xp, x):
    # numerically stable softplus
    return xp.logaddexp(0.0, x)


def _sigmoid(xp, x):
    return 1.0 / (1.0 + xp.exp(-x))
