# SVD-RNN

Learning in **SVD coordinates**. Represent a linear map as

```
W = U · diag(σ) · Vᵀ        (U, V orthogonal;  σ = singular values)
```

and learn it through that structure instead of as a flat block of weights:
keep `U, V` orthogonal, control `σ` for stability, and adapt to new tasks by
**retuning `σ` alone**. The package gives you this as a matrix (`SpectralMatrix`
/ `SpectralLinear`), as a single-layer recurrent network (`SVDRNN`), and as a
parameter-efficient adapter, across three backends.

The package name is `svd_rnn` — the recurrent network is the validated flagship —
but the spectral matrix and the σ-only adapter are general and not
recurrent-specific.

---

## Background

The spectral parameterization, the singular-value stability budget, and the
"reuse the basis, retune the gains" adapter originate in D. McNeill's doctoral
work — a preliminary version drove a simulated car controller at the IEEE
Intelligent Vehicles Symposium 2018, with the full treatment in the 2021 thesis.
This package keeps the parts that held up under controlled re-testing (below) and
drops the part that did not — the whole-matrix evolutionary "crossover", which
fails for a clear dimensional reason (see *Mechanism × dimensionality*).

Worth knowing: the direction/magnitude split at the heart of the σ-adapter —
singular **vectors** as reusable directions, singular **values** as tunable gains
— was independently rediscovered at scale in 2024 by the LLM fine-tuning
community (DoRA decomposes weights into magnitude and direction; PiSSA adapts the
principal singular components). Those methods do not carry a stability
certificate; the explicit operator-norm bound here is the feature this
implementation retains that they do not. See **References**.

---

## Install

The NumPy core has no ML-framework dependency:

```bash
pip install numpy            # core (scipy optional, used for expm if present)
pip install "jax[cpu]"       # optional: differentiable backend (gradient training)
pip install torch            # optional: nn.Module backend
```

Or just copy the `svd_rnn/` folder into your project — there is no build step.
The JAX and Torch backends are imported lazily, so neither is required to use the
core.

---

## Quickstart

**NumPy — inference, control rollouts, and gradient-free (DE / CMA-ES) training**

```python
import numpy as np
from svd_rnn import SpectralMatrix, SVDRNN

W = SpectralMatrix(8, sigma_mode="bounded", sigma_max=1.0)   # ||W||₂ ≤ 1
M = W.matrix()                       # dense 8×8 matrix
W.spectral_radius_bound()            # provable bound on the spectral radius

net = SVDRNN(n_in=3, n_hidden=16, n_out=2, phi="tanh", sigma_max=1.0)
Y = net.forward(X)                   # X: (batch, T, 3) → Y: (batch, T, 2)
y, h = net.step(x, h)                # one step, for online control

# parameter-efficient adaptation: reuse the basis, retune the n gains
net.freeze_basis()                   # only σ is now trainable
vec = net.trainable_vector()         # flat vector → hand to scipy DE / CMA-ES
net.set_trainable_vector(vec)
```

**JAX — differentiable training**

```python
from svd_rnn import jax_api as J
params = J.svd_rnn_init(key, n_in, n_hidden, n_out)
logits = J.svd_rnn_apply(params, X, sigma_max=1.1)           # near-orthogonal
mask   = J.freeze_mask(params, train_sigma_only=True)        # σ-only fine-tuning
```

**PyTorch — drop-in layers**

```python
from svd_rnn.torch_api import SpectralLinear, SVDRNN
layer = SpectralLinear(256, sigma_max=1.0)        # a well-conditioned nn.Linear
rnn   = SVDRNN(n_in, n_hidden, n_out)
rnn.freeze_basis()                                # train σ only
```

See `examples/` for a runnable copy-task training script (JAX) and a
gradient-free σ-recovery script (NumPy + Differential Evolution).

---

## Where it fits

The method is **not** a general-purpose large-scale sequence model — at scale it
is superseded (see below). It is a good fit when several of these hold:

- **Small, stable, recurrent models** — controllers, system identification,
  predictive maintenance, edge/online inference on constrained hardware. The
  recurrence is one-step-at-a-time anyway, so the parallel-training advantage of
  modern alternatives buys you nothing here.
- **A certifiable stability guarantee matters.** `sigma_max ≤ 1` bounds the
  operator norm of the recurrent map, giving a transparent, data-independent
  non-explosion certificate (`net.stability_margin()`).
- **Interpretability matters.** The SVD exposes "important input directions →
  important output directions" plus a per-mode gain you can inspect and monitor.
- **Parameter-efficient adaptation across a fleet of similar systems.** Ship one
  shared basis `(U, V)` and a tiny per-unit `σ` vector (`n` numbers per site) —
  the recurrent-control analogue of LoRA-style adapters.
- **Gradient-free objectives** (rewards, non-differentiable simulators). `σ` is
  low-dimensional, so DE / CMA-ES on it is tractable. Use the NumPy core's flat
  `trainable_vector()` interface.

## Tradeoffs (sometimes the simple model wins)

| axis | SVD-RNN method | note |
|---|---|---|
| model size | tiny (single layer, ~n² params, CPU-only) | simplest to deploy; no custom kernels |
| training time | poor at scale (sequential recurrence + an expensive orthogonal map), fine when sequences/models are small | the inner nonlinearity blocks the parallel scan that modern SSMs exploit |
| solution space | restricted to stable, norm-controlled dynamics | a *good* inductive bias when you know the system is stable and data is scarce |
| stability | hard operator-norm bound via `σ_max` | legible certificate; the eigenvalue bound used by SSMs is tighter but less transparent |
| interpretability | high (directions + gains) | most modern models give none |
| adaptation | `n` params via σ-only freeze | "good-enough cheap", not free; on a much harder target it does not fully match full retraining |

## When **not** to use it / what supersedes it

For large-scale sequence modeling (long-range benchmarks, language, audio), this
is **superseded** — and for principled reasons. The modern recurrent family
(S4 / S5 / DSS, the **Linear Recurrent Unit**, **Mamba**; plus gated linear
attention and transformers) makes the recurrence *linear*, which lets it train
as a parallel scan over sequence length while still running O(1)/step at
inference, and parameterizes the spectrum diagonally by complex eigenvalues —
cheaper than an `expm`/Householder map and a tighter stability handle. The one
per-step advantage here — a full matrix with an inner nonlinearity — has not, in
practice, been worth the lost parallelism at scale. Even in the small-model
niche, a diagonal-complex **LRU shrunk to controller scale** is a direct rival;
the full `UΣVᵀ` form earns its place only when you genuinely need a *nonlinear*,
full-matrix recurrence.

The one component that is architecture-independent and worth carrying forward
regardless is **"frozen basis + tiny tunable spectrum"** adaptation — it does not
care whether the basis came from an SVD, an SSM, or classical system ID. The 2024
PEFT methods (DoRA, PiSSA) adopt the same direction/magnitude split for frozen
transformers; what they omit, and this keeps, is the explicit spectral-norm
budget — so the open opportunity is a σ-style adapter that is *also* a stability
certificate.

---

## Rotations vs reflections (a real subtlety)

`kind="so"` parameterizes `U, V` via the matrix exponential → the rotation
component `SO(n)` (det +1), which is cheap and smooth but **cannot represent an
orientation-reversing map on its own**: with `σ ≥ 0` it can only produce
`det(W) ≥ 0`. If your target may have `det(W) < 0`, either keep
`allow_reflection=True` (lets the leading `σ` carry a sign — exactly one
reflection folded into `U`) or use `kind="o"` (Householder reflections, full
`O(n)`). `SpectralMatrix.from_matrix(M)` stores an explicit basis so it
reproduces any `M` exactly, including det −1 ones.

## API at a glance

- `SpectralMatrix(n, m=None, kind, sigma_mode, sigma_max, allow_reflection)` —
  `.matrix()`, `.singular_values()`, `.spectral_radius_bound()`,
  `.from_matrix(M)`, `.freeze_basis()`, `.trainable_vector()` /
  `.set_trainable_vector()`.
- `SVDRNN(n_in, n_hidden, n_out, phi, sigma_max, kind)` — `.forward(X)`,
  `.step(x, h)`, `.stability_margin()`, `.freeze_basis()`, flat-vector interface.
- `jax_api`: `spectral_dense_*`, `svd_rnn_*`, `freeze_mask`, `adam`.
- `torch_api`: `SpectralLinear`, `SVDRNN` (nn.Modules).

## Validation

Tested at small scale (single CPU, JAX) against real baselines:

- **Operator approximation** — gradient methods dominate the gradient-free
  search the original method used; for a *dense* target, plain dense Adam beats
  the SVD parameterization → spectral structure pays off via *constraints /
  transfer*, not raw fitting. Rotations-only hits a floor on `det < 0` targets;
  one reflection removes it.
- **Copy-memory task** — the spectral RNN (orthogonality *maintained*, σ≈1)
  reaches ~0.93 copy accuracy vs LSTM ~0.55 and vanilla RNN ~0.29; orthogonal
  *initialization alone* fails (it drifts off the manifold).
- **σ-only transfer** — retraining only the `n` singular values on a frozen
  transferred basis works **only because the basis transferred** (vs ≈0 on a
  random basis) and beats full cold training at ~86× fewer parameters.
- **Mechanism × dimensionality** — gradient-free search (DE / CMA-ES) is viable
  on the low-dim `σ` but collapses on the high-dim basis (this is why the
  original whole-matrix evolutionary crossover fails): use gradients (or
  transfer) for `U, V`, and DE/CMA on `σ` only in the gradient-free regime.

## References (background; not affiliated)

Provenance of the method:

This is a development of the ideas in:
- McNeill, *Training RNN simulated vehicle controllers using the SVD and
  evolutionary algorithms*, IEEE Intelligent Vehicles Symposium (IV), 2018.

Orthogonal/spectral recurrence:
- Helfrich, Willmott, Ye, *Orthogonal RNNs with Scaled Cayley Transform* (scoRNN), 2018.
- Lezcano-Casado, Martínez-Rubio, *Cheap Orthogonal Constraints* (expRNN), 2019.
- Gu, Goel, Ré, *Structured State Spaces* (S4), 2021.
- Orvieto et al., *Resurrecting Recurrent Neural Networks* (LRU), 2023.
- Gu, Dao, *Mamba: Selective State Spaces*, 2023.

Low-rank / spectral adaptation (the σ-adapter's modern relatives):
- Hu et al., *LoRA: Low-Rank Adaptation of LLMs*, 2021.
- Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, 2024 — magnitude/direction split.
- Meng et al., *PiSSA: Principal Singular Values and Singular Vectors Adaptation*, 2024.

## Status & license

Research implementation; small-scale validation. The PyTorch backend mirrors the
tested NumPy/JAX math but was not executed in the authoring environment — run
`python -m svd_rnn.torch_api` to self-test it. Add a license of your choice
before publishing (MIT recommended for this kind of utility).
