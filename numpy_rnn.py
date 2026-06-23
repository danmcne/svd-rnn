"""NumPy single-layer recurrent network with a spectral recurrent matrix.

    h_{t+1} = phi(W_hh h_t + W_ih x_t + b_h)
    y_t     = W_ho h_t + b_o

W_hh is a SpectralMatrix (U diag(sigma) V.T), so its operator norm -- and hence
the recurrence's stability -- is controlled directly by the singular values.

No autodiff: this class is for *inference*, for control rollouts, and for
*gradient-free* training (DE / CMA-ES). It exposes the whole parameter set as a
flat vector, and can restrict the trainable set to the singular values alone
(the transfer/adapter pattern). For gradient training use the JAX or PyTorch
backends instead.
"""
from __future__ import annotations
import numpy as np
from .numpy_api import SpectralMatrix


def tanh(x):           return np.tanh(x)
def bounded(x):        return np.clip(x, -1.0, 1.0)
def relu(x):           return np.maximum(x, 0.0)
PHIS = {"tanh": tanh, "bounded": bounded, "relu": relu, "identity": lambda x: x}


class SVDRNN:
    def __init__(self, n_in, n_hidden, n_out, phi="tanh", sigma_max=1.0,
                 kind="so", seed=None):
        rng = np.random.default_rng(seed)
        self.n_in, self.n_hidden, self.n_out = n_in, n_hidden, n_out
        self.phi = PHIS[phi] if isinstance(phi, str) else phi
        # spectral recurrent matrix, bounded near sigma_max for stability
        self.W_hh = SpectralMatrix(n_hidden, kind=kind, sigma_mode="bounded",
                                   sigma_max=sigma_max, seed=seed)
        self.W_ih = 0.1 * rng.standard_normal((n_hidden, n_in))
        self.b_h = np.zeros(n_hidden)
        self.W_ho = 0.1 * rng.standard_normal((n_out, n_hidden))
        self.b_o = np.zeros(n_out)
        self._readout_trainable = True

    # ----- rollout ----------------------------------------------------------
    def forward(self, X, h0=None, return_states=False):
        """X: (T, n_in) or (batch, T, n_in). Returns outputs of matching rank."""
        single = (X.ndim == 2)
        if single:
            X = X[None]
        B, T, _ = X.shape
        Whh = self.W_hh.matrix()
        h = np.zeros((B, self.n_hidden)) if h0 is None else np.asarray(h0)
        ys, hs = [], []
        for t in range(T):
            h = self.phi(X[:, t] @ self.W_ih.T + h @ Whh.T + self.b_h)
            ys.append(h @ self.W_ho.T + self.b_o)
            if return_states:
                hs.append(h)
        Y = np.stack(ys, axis=1)
        if single:
            Y = Y[0]
        return (Y, np.stack(hs, 1)) if return_states else Y

    def step(self, x, h):
        """One step, for online control: returns (y, h_next)."""
        h = self.phi(x @ self.W_ih.T + h @ self.W_hh.matrix().T + self.b_h)
        return h @ self.W_ho.T + self.b_o, h

    def stability_margin(self):
        """<= 1 means the recurrent map is non-expansive (with 1-Lipschitz phi)."""
        return self.W_hh.spectral_radius_bound()

    # ----- transfer / adapter -----------------------------------------------
    def freeze_basis(self, frozen=True, freeze_readout=False):
        """Train only the singular values (and optionally not the readout).

        This is the parameter-efficient adaptation pattern: keep the learned
        directions, retune the n gains. Combine with ``set_trainable_vector``
        and any black-box optimizer.
        """
        self.W_hh.freeze_basis(frozen)
        self._readout_trainable = not freeze_readout
        return self

    # ----- flat-vector interface for DE / CMA-ES ----------------------------
    def _readout_blocks(self):
        return ("W_ih", "b_h", "W_ho", "b_o")

    def trainable_vector(self):
        parts = [self.W_hh.trainable_vector()]
        if self._readout_trainable:
            parts += [self.__dict__[k].ravel() for k in self._readout_blocks()]
        return np.concatenate(parts)

    def set_trainable_vector(self, vec):
        vec = np.asarray(vec, dtype=float)
        nW = self.W_hh.n_trainable
        self.W_hh.set_trainable_vector(vec[:nW]); i = nW
        if self._readout_trainable:
            for k in self._readout_blocks():
                blk = self.__dict__[k]; sz = blk.size
                self.__dict__[k] = vec[i:i + sz].reshape(blk.shape); i += sz
        return self

    @property
    def n_trainable(self):
        n = self.W_hh.n_trainable
        if self._readout_trainable:
            n += sum(self.__dict__[k].size for k in self._readout_blocks())
        return int(n)
