"""Dependency-light NumPy API for the spectral (SVD) parameterization.

This is the part you want for inference, for control rollouts on constrained
hardware, and for *gradient-free* training (DE / CMA-ES / random search): there
is no autodiff here, just the parameterization plus helpers to extract and
inject the trainable parameters as a flat vector that any black-box optimizer
can drive.

Only dependency: numpy (scipy is used for expm if available; a pure-numpy
fallback is provided).
"""
from __future__ import annotations
import numpy as np
from . import _core

try:                                    # scipy.linalg.expm is accurate & fast
    from scipy.linalg import expm as _expm
except Exception:                       # fallback: truncated/​scaling-free series
    def _expm(A):                       # adequate for the small skew matrices here
        out = np.eye(A.shape[0]); term = np.eye(A.shape[0])
        for k in range(1, 30):
            term = term @ A / k
            out = out + term
        return out


class SpectralMatrix:
    """A matrix W = U diag(sigma) V.T stored via unconstrained parameters.

    Parameters
    ----------
    n, m : int
        Output and input dimensions (W is n x m). m defaults to n.
    kind : {"so", "o"}
        Orthogonal parameterization: "so" = rotations via matrix exp (cheap,
        smooth); "o" = Householder reflections (reaches det = -1). See README.
    sigma_mode : {"bounded", "nonneg", "free"}
        How raw params map to singular values. "bounded" (sigma_max * sigmoid)
        keeps W near-orthogonal and is the right choice for stable recurrences.
    sigma_max : float
        Upper bound on singular values when sigma_mode == "bounded". This is a
        hard bound on the operator norm ||W||_2, hence on the spectral radius.
    allow_reflection : bool
        If True and kind == "so", the leading singular value may be negative,
        giving the otherwise rotation-only map access to det(W) < 0 targets.
    seed : int | None
        RNG seed for initialization.
    """

    def __init__(self, n, m=None, kind="so", sigma_mode="bounded",
                 sigma_max=1.0, allow_reflection=True, seed=None):
        self.n = int(n)
        self.m = int(n if m is None else m)
        self.k = min(self.n, self.m)
        self.kind = kind
        self.sigma_mode = sigma_mode
        self.sigma_max = float(sigma_max)
        self.allow_reflection = bool(allow_reflection)
        rng = np.random.default_rng(seed)
        if kind == "so":
            self.pU = 0.05 * rng.standard_normal((self.n, self.n))
            self.pV = 0.05 * rng.standard_normal((self.m, self.m))
        elif kind == "o":
            self.pU = rng.standard_normal((self.n, self.n))
            self.pV = rng.standard_normal((self.m, self.m))
        elif kind == "raw":
            self.pU = np.eye(self.n)
            self.pV = np.eye(self.m)
        else:
            raise ValueError(f"unknown kind: {kind!r}")
        # init singular values near sigma_max (near-orthogonal) when bounded
        self.s_raw = np.full(self.k, 2.0)
        # which blocks are trainable (used by the flat-vector interface)
        self._train = {"pU": True, "pV": True, "s_raw": True}

    # ----- the core map -----------------------------------------------------
    def _sigma(self):
        return np.asarray(_core.map_sigma(np, self.s_raw, self.sigma_mode,
                                          self.sigma_max,
                                          self.allow_reflection and self.kind == "so"))

    def matrix(self):
        """Return the dense matrix W = U diag(sigma) V.T."""
        return np.asarray(_core.build_W(np, _expm, self.pU, self.pV,
                                        self._sigma(), self.kind))

    def singular_values(self):
        return self._sigma()

    def spectral_radius_bound(self):
        """Upper bound on the spectral radius of W (= max singular value).

        For a recurrence h <- phi(W h + ...) with a 1-Lipschitz phi, keeping this
        <= 1 guarantees the map is non-expansive (a practical stability handle).
        """
        return float(np.max(np.abs(self._sigma())))

    # ----- warm starting from a known matrix --------------------------------
    @classmethod
    def from_matrix(cls, M, **kw):
        """Initialize so that W reproduces a given matrix M exactly (via its SVD).

        Useful for "pre-programming" a layer from a least-squares solution or
        domain knowledge and then refining it -- an original thesis idea. The
        basis is stored with kind="raw" (explicit orthogonal U, V) so the
        reconstruction is exact even when U or V has determinant -1.

        Typical use: ``from_matrix(M).freeze_basis()`` then tune sigma only.
        If you intend to refine U, V with gradients, re-orthogonalize them
        periodically or rebuild with kind in {"so", "o"}.
        """
        M = np.asarray(M, dtype=float)
        n, m = M.shape
        obj = cls(n, m, kind="raw", sigma_mode="free", **kw)
        U, s, Vt = np.linalg.svd(M, full_matrices=True)
        obj.pU = U
        obj.pV = Vt.T
        obj.s_raw = s[:obj.k].copy()
        return obj

    # ----- flat-vector interface for DE / CMA-ES / scipy.optimize -----------
    def freeze_basis(self, frozen=True):
        """Freeze U and V; only sigma remains trainable (the transfer/adapter
        pattern: reuse a learned basis, retune the n-vector of gains)."""
        self._train["pU"] = not frozen
        self._train["pV"] = not frozen
        return self

    def trainable_vector(self):
        """Concatenate the trainable parameter blocks into one 1-D vector."""
        parts = [self.__dict__[k].ravel() for k in ("pU", "pV", "s_raw") if self._train[k]]
        return np.concatenate(parts) if parts else np.zeros(0)

    def set_trainable_vector(self, vec):
        """Inverse of ``trainable_vector``: write a flat vector back into params."""
        vec = np.asarray(vec, dtype=float); i = 0
        for k in ("pU", "pV", "s_raw"):
            if not self._train[k]:
                continue
            block = self.__dict__[k]; sz = block.size
            self.__dict__[k] = vec[i:i + sz].reshape(block.shape); i += sz
        return self

    @property
    def n_trainable(self):
        return int(sum(self.__dict__[k].size for k in ("pU", "pV", "s_raw") if self._train[k]))


# ---- helpers for from_matrix --------------------------------------------------


def _invert_sigma(s, mode, sigma_max):
    s = np.asarray(s, dtype=float)
    if mode == "free":
        return s
    if mode == "nonneg":                       # softplus^{-1}
        return np.log(np.expm1(np.clip(s, 1e-6, None)))
    if mode == "bounded":                      # sigmoid^{-1}(s / sigma_max)
        r = np.clip(s / sigma_max, 1e-6, 1 - 1e-6)
        return np.log(r / (1 - r))
    raise ValueError(mode)
