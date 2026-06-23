"""Train a spectral SVD-RNN on the copy-memory task with JAX (gradient).

The copy task is the canonical long-range-memory benchmark: remember K symbols
across a lag of T blank steps. It is where ordinary RNNs vanish/explode and a
spectral (near-orthogonal) recurrence wins. Requires: pip install "jax[cpu]".

Run:  python examples/jax_copy_task.py
"""
import jax, jax.numpy as jnp, numpy as np
from spectral_svd import jax_api as J

A_SYM, K, T = 6, 5, 20          # alphabet, #symbols to copy, lag
N_CLASS = A_SYM + 2             # + blank(0) + delimiter
nh, B, steps = 32, 128, 4000

def make_batch(key):
    syms = jax.random.randint(key, (B, K), 1, A_SYM + 1)
    L = T + 2 * K
    x = jnp.zeros((B, L), int).at[:, :K].set(syms).at[:, K + T - 1].set(A_SYM + 1)
    y = jnp.zeros((B, L), int).at[:, K + T:].set(syms)
    return jax.nn.one_hot(x, N_CLASS), y

key = jax.random.PRNGKey(0)
params = J.svd_rnn_init(key, N_CLASS, nh, N_CLASS)

def loss(p, batch):
    xoh, y = batch
    logits = J.svd_rnn_apply(p, xoh, sigma_max=1.1)
    return -jnp.mean(jnp.sum(jax.nn.one_hot(y, N_CLASS) * jax.nn.log_softmax(logits), -1))

vg = jax.jit(jax.value_and_grad(loss))
keys = (jax.random.fold_in(key, i) for i in range(10**9))
data = (make_batch(k) for k in keys)
params, hist = J.adam(vg, params, data, steps=steps, lr=2e-3)

# evaluate copy accuracy on the answer block
xoh, y = make_batch(jax.random.PRNGKey(999))
pred = jnp.argmax(J.svd_rnn_apply(params, xoh, sigma_max=1.1), -1)
acc = float(jnp.mean((pred[:, -K:] == y[:, -K:])))
baseline = K * np.log(A_SYM) / (T + 2 * K)
print(f"final loss {hist[-1]:.4f} (memoryless baseline {baseline:.4f}) | copy acc {acc:.3f}")
