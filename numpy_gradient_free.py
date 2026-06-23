"""Gradient-free singular-value recovery with NumPy + Differential Evolution.

Demonstrates the validated finding: sigma is low-dimensional (n values), so
black-box optimizers (DE / CMA-ES) fit it well -- the right tool when the
objective is a non-differentiable reward (e.g. closed-loop control), where
gradients are unavailable. (For a differentiable loss, gradient descent on
sigma is more sample-efficient -- use the JAX/Torch backends.)

Scenario: a target operator W* = U diag(sigma*) V^T is given. A model SHARES
the basis (U, V) but must recover the n singular values by Differential
Evolution -- exactly the "reuse the basis, retune the gains" transfer pattern.

Run:  python examples/numpy_gradient_free.py
"""
import numpy as np
from spectral_svd import SpectralMatrix

rng = np.random.default_rng(0)
N = 10

# --- target operator with known, varied singular values ---
target = SpectralMatrix(N, kind="so", sigma_mode="bounded", sigma_max=1.0, seed=1)
target.s_raw = rng.uniform(-3.0, 3.0, N)            # the sigma* we must recover
W_star = target.matrix()
sigma_star = target.singular_values()

# --- model: SAME basis, singular values to be found ---
model = SpectralMatrix(N, kind="so", sigma_mode="bounded", sigma_max=1.0, seed=1)
model.pU, model.pV = target.pU, target.pV           # share the orthogonal basis
model.freeze_basis(True)                            # train sigma only (n params)
print(f"recovering {model.n_trainable} parameters (sigma only) out of {N*N} matrix entries")

def objective(vec):                                 # Frobenius residual to W*
    model.set_trainable_vector(vec)
    return float(np.linalg.norm(model.matrix() - W_star))

start = objective(np.zeros(N))
bounds = [(-6.0, 6.0)] * N
try:
    from scipy.optimize import differential_evolution
    res = differential_evolution(objective, bounds, maxiter=200, tol=1e-10,
                                 seed=0, polish=True)
    best, final = res.x, res.fun
except Exception:                                   # tiny fallback DE
    NP, d = 40, N; pop = rng.uniform(-6, 6, (NP, d)); fit = np.array([objective(p) for p in pop])
    for _ in range(200):
        for i in range(NP):
            a, b, c = pop[rng.choice(NP, 3, replace=False)]
            cand = np.where(rng.random(d) < 0.9, np.clip(a + 0.6*(b-c), -6, 6), pop[i])
            fc = objective(cand)
            if fc < fit[i]: pop[i], fit[i] = cand, fc
    best, final = pop[np.argmin(fit)], fit.min()

model.set_trainable_vector(best)
print(f"Frobenius residual  start {start:.4f}  ->  recovered {final:.6f}")
print("recovered sigma:", np.round(np.sort(model.singular_values())[::-1], 3))
print("target    sigma:", np.round(np.sort(sigma_star)[::-1], 3))
