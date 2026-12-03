# HCCGN Python Mathematical Core

**Branch:** `feat/hccgn-pulloop-python-core`  
**Module:** `hccgn_core.py`  
**Runtime:** Python 3.10+; standard library only.

## Included

- Exact-integer Fibonacci recurrence with Decimal evaluation of the golden-ratio residual.
- Separate signed residual/polarity and nonnegative convergence magnitude.
- Explicit error-parameterized HOPE horizon mapping:
  `r_reference + r_s * ln(E_n)`.
- Separate physical Schwarzschild tortoise-coordinate helper, requiring (r > r_s).
- Reversible anisotropic scaling plus sphere inversion.
- Uniform-field Lorentz/gravity trajectory integration using classical RK4.
- Canonical Hamiltonian evaluation from caller-supplied potentials.
- Pulloop bounded recursive state updates and append-only SHA-256 hash-chained receipts.
- Four-lane forward/reverse round-trip helper and common-origin multi-trajectory generator.

## Run

From the repository root:

```bash
python python/hccgn_core.py
python -m unittest discover -s python -p 'test_*.py' -v
```

## Model boundaries

The Fibonacci residual is dimensionless. The error-parameterized horizon coordinate is a model mapping, not a physical Schwarzschild coordinate unless the caller establishes the required radial-offset equivalence. The RK4 trajectory integrator is not symplectic. The Hamiltonian helper evaluates the canonical expression from supplied potentials; it does not infer fields or prove a physical theory.

The receipt ledger is append-only within the running process. Durable storage, cross-process recovery, signatures, and integration with the TypeScript Memory Fabric remain adapter/integration work and are not claimed as implemented here.
