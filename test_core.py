"""Tests for the dependency-light NumPy core (run with: pytest, or python -m)."""
import numpy as np
from spectral_svd import SpectralMatrix, SVDRNN


def test_orthogonality_and_bound():
    W = SpectralMatrix(8, kind="so", sigma_mode="bounded", sigma_max=1.0, seed=0)
    M = W.matrix()
    assert np.linalg.norm(M, 2) <= 1.0 + 1e-5            # operator norm bounded
    assert abs(W.spectral_radius_bound() - np.linalg.norm(M, 2)) < 1e-5


def test_reflection_determinant():
    # SO(n) + nonneg sigma can only make det(W) >= 0...
    pos = SpectralMatrix(5, kind="so", sigma_mode="nonneg",
                         allow_reflection=False, seed=1)
    assert np.linalg.det(pos.matrix()) >= -1e-9
    # ...allowing a signed leading sigma reaches det(W) < 0.
    refl = SpectralMatrix(5, kind="so", sigma_mode="nonneg",
                          allow_reflection=True, seed=1)
    refl.s_raw = refl.s_raw.copy(); refl.s_raw[0] = -2.0
    assert np.linalg.det(refl.matrix()) < 0


def test_from_matrix_exact():
    A = np.random.default_rng(3).standard_normal((5, 7))
    S = SpectralMatrix.from_matrix(A)
    assert np.linalg.norm(S.matrix() - A) < 1e-8


def test_flat_vector_roundtrip_and_freeze():
    net = SVDRNN(3, 8, 2, seed=0)
    v = net.trainable_vector()
    net.set_trainable_vector(v)
    assert np.allclose(net.trainable_vector(), v)
    full = net.n_trainable
    net.freeze_basis(freeze_readout=True)
    assert net.n_trainable == 8                          # sigma only (n_hidden)
    assert net.n_trainable < full


def test_rnn_forward_shapes():
    net = SVDRNN(3, 8, 2, seed=0)
    assert net.forward(np.zeros((4, 10, 3))).shape == (4, 10, 2)
    assert net.forward(np.zeros((10, 3))).shape == (10, 2)        # unbatched


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("all core tests passed")
