# SVD-RNN

**Archived. This code is not maintained and does not install as published.** The
idea it explores is sound but was already known, and in the test below it showed
no advantage over simpler alternatives. This page says what the idea is, where
to find it done better, and what is wrong with the code.

## The idea

Write a weight matrix through its singular value decomposition,

```
W = U · diag(σ) · Vᵀ        (U, V orthogonal;  σ = singular values)
```

and treat the two parts differently. The singular vectors `U, V` are kept as the
structure of the map. The singular values `σ` are gains, which can be limited for
stability or retuned to adapt a trained network to a related task: `n` numbers
instead of `n²`.

The useful part needs no package. For a trained matrix `W0`:

```python
import numpy as np

U, s, Vt = np.linalg.svd(W0, full_matrices=False)

def retuned(gains, cap=1.0):
    """W0 with new singular values, each kept in [0, cap]."""
    return (U * np.clip(gains, 0.0, cap)) @ Vt
```

`retuned(s)` gives back `W0` if no singular value of `W0` exceeds the cap. The
largest singular value of the result never exceeds the cap, so in a recurrence
`h ← φ(W h + input)` with `φ` = tanh or ReLU:

- with `cap ≤ 1`, two states that receive the same input never move further apart;
- with `cap < 1`, they converge.

This is a statement about the network alone. It does not show that a controller
is stable in closed loop with the system it controls.

## Earlier and better work

| Part of the idea | See |
|---|---|
| Adapting a trained network by changing only its singular values | Xue, Jiang and Dai 2014 (speech); FSGAN 2020; SVF 2022; SVDiff 2023; SVFT 2024 |
| A recurrent matrix trained in SVD form with bounded singular values | Vorontsov et al. 2017; Spectral-RNN 2018 |
| Adapters with a guaranteed norm bound | NB-LoRA 2025 |

An earlier version of this page said that DoRA and PiSSA had rediscovered the
idea in 2024, and that an adapter with a norm bound was an open opportunity. Both
statements were wrong. DoRA and PiSSA are different methods, and the work in the
table came first or has since filled the gap.

## What a controlled test showed

A 32-unit network was trained to recall six symbols after a delay of 25 steps,
then adapted to a delay of 40. Each figure is the mean recall accuracy over four
seeds. In every row the recurrent matrix has norm at most 1.

| What was retrained | Numbers changed | Accuracy |
|---|---:|---:|
| Nothing | 0 | 0.098 |
| Singular values | 32 | 0.273 |
| One gain per neuron | 32 | 0.274 |
| Gains along random directions (two draws) | 32 | 0.222, 0.231 |
| Output layer only | 330 | 0.735 |

- Retuning the singular values helped, but no more than one gain per neuron.
- Retraining the output layer helped far more and leaves the norm bound untouched.
- The bound cost nothing visible on the original task: accuracy was 0.821 with
  singular values limited to 1.0 and 0.826 with a limit of 1.1.

The trained matrix had nearly equal singular values, so its singular directions
were barely defined. This test does not settle the question for matrices whose
singular values differ widely. The test scripts are not in this repository.

Earlier versions of this page reported other comparisons, with an LSTM, a plain
RNN, training from scratch and gradient-free search. Their scripts were not kept,
and the claim that retuning beats training from scratch did not hold up: training
from scratch won in two of four seeds. Please do not rely on those figures.

## Known defects

None of these will be fixed.

- `pip install .` succeeds but installs no code, because the modules are not in a
  package folder.
- The tests and both examples import the package's former name, `spectral_svd`,
  and fail.
- `SVDRNN.freeze_basis()` leaves the input and output weights trainable. Only
  `freeze_basis(freeze_readout=True)` leaves the singular values alone.
- `SpectralMatrix.from_matrix()` ignores `sigma_max`, so retuning after it is not
  bounded.
- The JAX and PyTorch networks default to `sigma_max=1.1`, which is outside the
  stability condition above.
- Without SciPy, the matrix exponential is inaccurate for large parameters, and
  the reported bound can then be far below the true norm.
- The PyTorch version was published without having been run.

## References

- D. McNeill, *Training RNN simulated vehicle controllers using the SVD and
  evolutionary algorithms*, IEEE Intelligent Vehicles Symposium, 2018. The origin
  of this code; it suggests keeping `U, V` and storing one `σ` per race track.
- S. Xue, H. Jiang, L.-R. Dai, *Speaker adaptation of hybrid NN/HMM model for
  speech recognition based on singular value decomposition*, ISCSLP 2014.
- E. Vorontsov et al., *On orthogonality and learning recurrent networks with
  long term dependencies*, 2017. arXiv:1702.00071
- J. Zhang, Q. Lei, I. S. Dhillon, *Stabilizing Gradients for Deep Neural Networks
  via Efficient SVD Parameterization* (Spectral-RNN), 2018. arXiv:1803.09327
- E. Robb et al., *Few-Shot Adaptation of Generative Adversarial Networks*
  (FSGAN), 2020. arXiv:2010.11943
- Y. Sun et al., *Singular Value Fine-tuning: Few-shot Segmentation requires
  Few-parameters Fine-tuning* (SVF), 2022. arXiv:2206.06122
- L. Han et al., *SVDiff: Compact Parameter Space for Diffusion Fine-Tuning*,
  2023. arXiv:2303.11305
- V. Lingam et al., *SVFT: Parameter-Efficient Fine-Tuning with Singular Vectors*,
  2024. arXiv:2405.19597
- R. Wang, K. Dvijotham, I. R. Manchester, *Norm-Bounded Low-Rank Adaptation*
  (NB-LoRA), 2025. arXiv:2501.19050

MIT license.
