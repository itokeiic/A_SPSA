# A_SPSA
This is the source code for adaptive initial step size selection for SPSA.

Ito, K., Dhaene, T. Adaptive initial step size selection for Simultaneous Perturbation Stochastic Approximation. SpringerPlus 5, 200 (2016). https://doi.org/10.1186/s40064-016-1823-3

## Changes in November 2026

The defaults of `spsa()` changed in both `A_SPSA.py` and `A_SPSA.jl`. Calls that rely on the defaults now give
different results.

| Parameter | Old default | New default | Why |
|---|---|---|---|
| `deltax_0` | `0.1` | `None` (Julia: `nothing`), computed as the smallest bound range, `min(upper - lower)` | This is the rule in Algorithm 2 of the paper. A fixed `0.1` depends on the units of the parameters, and the adaptive step can only shrink a step that is too large, never grow one that is too small. |
| `relaxation` | `True` | `False` | Relaxation is not part of the published algorithm. Once the divergence count exceeds `int(0.05*maxiter)`, it resets the gain `a` to its initial value and loosens the divergence threshold. When `maxiter < 20` it fires at every divergence and undoes the halving of `a`. |

A step as large as the bound range relies on `adaptive_step=True`, which is still the default. If you turn
`adaptive_step` off, pass a smaller `deltax_0`.

To reproduce results obtained before these changes, pass the old values explicitly. In Python this gives identical
results, except in the rare runs changed by the zero-gradient fix below:

```python
spsa(x0, func, bounds=bounds, deltax_0=0.1, relaxation=True)          # Python
```

```julia
spsa(x0, func; bounds=bounds, deltax_0=0.1, relaxation=true)          # Julia
```

The same changes also include two fixes:
- **Zero gradient.** If the first gradient estimate is exactly zero (for example on a plateau), the automatic gain
  used to be infinite and the parameters became NaN. The gain is now set at the first iteration with a nonzero
  gradient estimate, and no step is taken before then.
- **Julia version.** Its iteration counter now starts at 0, as in the Python version, so the step-size schedules
  match. Given the same random numbers, the two versions now take the same steps. It also no longer raises
  `UndefVarError` when relaxation fires after the first iteration. Because of the schedule change, Julia results
  differ from earlier ones even with the old defaults passed explicitly.

Commits: `f48c295` (fixes), `8c57812` (`relaxation`), `681e35c` (`deltax_0`).
