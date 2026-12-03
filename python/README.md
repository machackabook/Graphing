# HCCGN Python computational core

Python 3.10+, standard library only.

## Existing exact / numeric core

```bash
python python/hccgn_core.py
python -m unittest discover -s python -p 'test_hccgn_core.py' -v
```

The original module retains exact Fibonacci integer recurrence, Decimal golden residuals,
the chosen error-bound horizon mapping, reversible geometry, E/B/gravity vec3 dynamics,
the caller-supplied canonical Hamiltonian, bounded Pulloop updates, and in-memory
hash-chained receipts.

## Fusion and special-function layer

```bash
python python/hccgn_fusion.py
python -m unittest discover -s python -p 'test_hccgn_fusion.py' -v
```

`hccgn_fusion.py` is additive. It does not replace the original core.

- `RotationField` implements time-dependent spherical angular-velocity vector
  R(theta, phi, t).
- `Oscillation` implements signed S(t). Positive values expand, negative values
  contract, and zero is the neutral boundary.
- `FusionCore` composes the existing RK4 Lorentz/gravity step, Rodrigues rotation,
  radial exponential scaling, and the selected horizon offset.
- `Fields.electric` is a 3-component vector (V/m), consumed by the Lorentz force.
- `erf_series`, `erfc_asymptotic`, `erfc_bridge`, and `inverse_erfc` provide
  series, positive-tail asymptotic, symmetry, and bracketed inverse evaluation.
- `regularized_gamma_p/q`, `regularized_beta_i`, and
  `confluent_hypergeometric_1f1` provide real-domain numerical implementations.

## Horizon convention — preserve exactly

`error_horizon_coordinate(error_bound, r_reference, r_s)` remains

`r_reference + r_s * ln(error_bound)`

with `error_bound > 0`. The error bound is passed directly to the logarithm.
It is not silently replaced with `r/r_s - 1`. This is a chosen computational
offset mapping, not automatically a physical Schwarzschild tortoise coordinate.
The separate `schwarzschild_tortoise_radius(r, r_s)` function retains the physical
domain `r > r_s`.


## Temporal–Rotational Reference Layer

`hccgn_time_reference.py` adds a deterministic UTC/JD/MJD/Unix and sidereal
coordinate layer. It calculates GMST and optional LMST from a timezone-aware
`datetime`, using the compact J2000 GMST polynomial supplied in the project
specification. `rotate_about_sidereal_z` provides an explicit coordinate-frame
rotation using GMST or LMST; it does not add a force or silently modify the
Hamiltonian equations.

Pulloop accepts optional `epoch_utc` and `sidereal_longitude_deg` arguments.
Every initialization/tick receipt then includes a `temporal_reference` snapshot
evaluated at `epoch_utc + state.time`. If longitude is omitted, GMST is recorded
and LMST fields remain null. For the supplied fixed-offset Little Rock example,
use `epoch_utc=datetime(2026, 12, 3, 4, 0, tzinfo=timezone(timedelta(hours=-6)))`
and `sidereal_longitude_deg=-92.2896`.

The polynomial is a reproducible approximation, not precision observatory-grade
Earth orientation. It does not apply UT1-UTC, polar motion, or a modern
precession/nutation correction model. Civil timezone/DST selection remains the
caller's responsibility; pass a timezone-aware instant. The sidereal phase is
a reference coordinate, not evidence of a physical coupling to software state.

## Scientific and numerical boundaries

- Classical RK4 is not symplectic.
- The fusion radial/rotation coupling is an explicit model layer, not a consequence
  derived from the electromagnetic Hamiltonian.
- The canonical Hamiltonian remains
  `H = |p - qA|^2/(2m) + q*Phi + m*Phi_g`, with caller-supplied potentials.
- `erfc` is evaluated directly with the platform's stable library function in the
  central region; the asymptotic expansion is used only in the tails and checked
  against the library result. An asymptotic series is truncated, not summed forever.
- The incomplete gamma/beta and 1F1 routines have explicit real-domain contracts.
  Extreme parameters may require a scaled arbitrary-precision backend.
- The in-memory receipt ledger is not durable storage and does not provide signatures
  or cross-process recovery.
- No Wolfram Engine / WolframLanguageSession is bundled. A future Wolfram adapter
  must be optional and capability-detected rather than assumed available.
- “Tetrachoric” is not treated as a generic special-function family here: if the
  intended tetrachoric transform is a particular user-defined piecewise mapping,
  its defining equation must be attached before it is coded as canonical.
