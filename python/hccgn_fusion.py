#!/usr/bin/env python3
"""
[SS][TDOC-HCCGN-FUSION-CORE-v3.0.0]
NEXUS / GAIA — HCCGN · GoldenSpaceTimeBridge · Pulloop

Additive fusion layer. Imports the established hccgn_core primitives without
replacing them. The horizon convention is intentionally preserved:
    r*_E = r_reference + r_s * ln(error_bound)
The positive error_bound is passed directly to ln; it is NOT silently mapped
to (r/r_s - 1). This remains a model coordinate unless independently calibrated.

R(theta,phi,t) is represented as a time-varying angular-velocity vector.
S(t) is a signed radial growth rate: S>=0 expands; S<0 contracts.
Fields.electric is a genuine vec3 input to the Lorentz force.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from decimal import Decimal
from typing import Literal

from hccgn_core import (
    Fields, Particle, Vec3, _add, _cross, _dot, _finite_vec,
    _norm, _scale, error_horizon_coordinate, golden_residual,
    lorentz_gravity_acceleration, rk4_trajectory_step,
)

Branch = Literal["EXPANSION", "CONTRACTION", "STATIC"]


def _clamp_unit(x: float) -> float:
    return max(-1.0, min(1.0, x))


def erf_series(x: float, tolerance: float = 1e-16, max_terms: int = 10000) -> float:
    """Maclaurin erf series, restricted to |x|<=4 to avoid cancellation loss."""
    if not math.isfinite(x) or abs(x) > 4.0 or tolerance <= 0 or max_terms < 1:
        raise ValueError("require finite |x|<=4, positive tolerance, and positive max_terms")
    term = x
    total = x
    for n in range(1, max_terms):
        term *= -(x * x) / n
        add = term / (2 * n + 1)
        total += add
        if abs(add) <= tolerance * max(1.0, abs(total)):
            return (2.0 / math.sqrt(math.pi)) * total
    raise ArithmeticError("erf Maclaurin series did not converge within max_terms")


def erfc_asymptotic(x: float, max_terms: int = 100) -> float:
    """
    Poincare asymptotic erfc expansion for x>0.
    Terms are truncated at the smallest term; asymptotic is not a convergent series.
    """
    if not math.isfinite(x) or x <= 0:
        raise ValueError("asymptotic erfc requires finite x > 0")
    inv2 = 1.0 / (2.0 * x * x)
    term = 1.0
    total = 1.0
    previous = abs(term)
    for n in range(1, max_terms):
        term *= -(2 * n - 1) * inv2
        magnitude = abs(term)
        if magnitude >= previous:
            break
        total += term
        previous = magnitude
    return math.exp(-x * x) * total / (x * math.sqrt(math.pi))


@dataclass(frozen=True)
class SpecialValue:
    value: float
    method: str
    reference_value: float | None = None
    absolute_difference: float | None = None


def erfc_bridge(x: float, switch: float = 4.0) -> SpecialValue:
    """
    Exact-to-approximate bridge:
      |x|<=switch: platform libm erfc (stable complementary value)
      x>switch: asymptotic expansion, checked against libm for diagnostics
      x< -switch: use erfc(-x)=2-erfc(x), avoiding a negative-tail expansion.
    """
    if not math.isfinite(x) or switch <= 0:
        raise ValueError("finite x and positive switch required")
    reference = math.erfc(x)
    if abs(x) <= switch:
        return SpecialValue(reference, "LIBM_EXACT_FUNCTION")
    if x > switch:
        value = erfc_asymptotic(x)
        return SpecialValue(value, "POSITIVE_TAIL_ASYMPTOTIC", reference,
                            abs(value - reference))
    tail = erfc_asymptotic(-x)
    value = 2.0 - tail
    return SpecialValue(value, "NEGATIVE_TAIL_SYMMETRY_ASYMPTOTIC",
                        reference, abs(value - reference))


def inverse_erfc(y: float, tolerance: float = 1e-13, max_iterations: int = 256) -> float:
    """Monotone bracketed inverse erfc on 0<y<2; no external package required."""
    if not (math.isfinite(y) and 0.0 < y < 2.0):
        raise ValueError("inverse_erfc domain is 0 < y < 2")
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("invalid solver controls")
    lo, hi = -1.0, 1.0
    while math.erfc(lo) < y:
        lo *= 2.0
    while math.erfc(hi) > y:
        hi *= 2.0
    x = (lo + hi) / 2.0
    for _ in range(max_iterations):
        fx = math.erfc(x) - y
        if abs(fx) <= tolerance * max(1.0, y):
            return x
        if fx > 0:
            lo = x
        else:
            hi = x
        derivative = -2.0 / math.sqrt(math.pi) * math.exp(-x * x)
        candidate = x - fx / derivative if derivative != 0 else math.nan
        x = candidate if math.isfinite(candidate) and lo < candidate < hi else (lo + hi) / 2.0
        if hi - lo <= tolerance * max(1.0, abs(x)):
            return (lo + hi) / 2.0
    raise ArithmeticError("inverse_erfc failed to converge")


def regularized_gamma_p(a: float, x: float, tolerance: float = 1e-14,
                        max_iterations: int = 10000) -> float:
    """Regularized lower incomplete gamma P(a,x), using series/continued fraction."""
    if not (math.isfinite(a) and math.isfinite(x)) or a <= 0 or x < 0:
        raise ValueError("require finite a>0 and x>=0")
    if x == 0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = total = 1.0 / a
        for _ in range(max_iterations):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * tolerance:
                return min(1.0, max(0.0, total * math.exp(-x + a * math.log(x) - gln)))
        raise ArithmeticError("incomplete gamma series did not converge")
    # Lentz continued fraction for Q; return P=1-Q.
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / (b if abs(b) > tiny else tiny)
    h = d
    for i in range(1, max_iterations + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny: d = tiny
        c = b + an / c
        if abs(c) < tiny: c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= tolerance:
            q = math.exp(-x + a * math.log(x) - gln) * h
            return min(1.0, max(0.0, 1.0 - q))
    raise ArithmeticError("incomplete gamma continued fraction did not converge")


def regularized_gamma_q(a: float, x: float, tolerance: float = 1e-14,
                        max_iterations: int = 10000) -> float:
    """Regularized upper incomplete gamma Q(a,x), retaining upper-tail precision."""
    if not (math.isfinite(a) and math.isfinite(x)) or a <= 0 or x < 0:
        raise ValueError("require finite a>0 and x>=0")
    if x == 0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - regularized_gamma_p(a, x, tolerance, max_iterations)
    gln = math.lgamma(a)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / (b if abs(b) > tiny else tiny)
    h = d
    for i in range(1, max_iterations + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny: d = tiny
        c = b + an / c
        if abs(c) < tiny: c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= tolerance:
            q = math.exp(-x + a * math.log(x) - gln) * h
            return min(1.0, max(0.0, q))
    raise ArithmeticError("upper incomplete gamma continued fraction did not converge")


def _beta_fraction(a: float, b: float, x: float, tolerance: float,
                   max_iterations: int) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    tiny = 1e-300
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny: d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny: d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny: c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny: d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny: c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < tolerance:
            return h
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def regularized_beta_i(a: float, b: float, x: float, tolerance: float = 1e-14,
                        max_iterations: int = 10000) -> float:
    """Regularized incomplete beta I_x(a,b), positive a,b and x in [0,1]."""
    if not all(map(math.isfinite, (a, b, x))) or a <= 0 or b <= 0 or not 0 <= x <= 1:
        raise ValueError("require a,b>0 and x in [0,1]")
    if x == 0: return 0.0
    if x == 1: return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        value = front * _beta_fraction(a, b, x, tolerance, max_iterations) / a
    else:
        value = 1.0 - front * _beta_fraction(b, a, 1.0 - x, tolerance, max_iterations) / b
    return min(1.0, max(0.0, value))


def confluent_hypergeometric_1f1(a: float, b: float, z: float,
                                  tolerance: float = 1e-14,
                                  max_iterations: int = 100000) -> float:
    """Real 1F1(a;b;z) power series; rejects denominator poles."""
    if not all(map(math.isfinite, (a, b, z))) or b <= 0:
        raise ValueError("require finite a,z and b>0 (no denominator pole)")
    term = total = 1.0
    for n in range(1, max_iterations + 1):
        term *= ((a + n - 1.0) * z) / ((b + n - 1.0) * n)
        total += term
        if abs(term) <= tolerance * max(1.0, abs(total)):
            return total
        if not math.isfinite(total):
            raise OverflowError("1F1 power series overflow; use a scaled/asymptotic backend")
    raise ArithmeticError("1F1 series did not converge within max_iterations")


def rotation_vector(theta: float, phi: float, magnitude: float = 1.0) -> Vec3:
    """Spherical angular-velocity vector: theta polar, phi azimuth."""
    if not all(map(math.isfinite, (theta, phi, magnitude))):
        raise ValueError("rotation parameters must be finite")
    return (magnitude * math.sin(theta) * math.cos(phi),
            magnitude * math.sin(theta) * math.sin(phi),
            magnitude * math.cos(theta))


@dataclass(frozen=True)
class RotationField:
    theta0: float
    phi0: float
    omega_theta: float = 0.0
    omega_phi: float = 0.0
    magnitude: float = 1.0

    def at(self, t: float) -> Vec3:
        if not math.isfinite(t):
            raise ValueError("time must be finite")
        return rotation_vector(self.theta0 + self.omega_theta * t,
                               self.phi0 + self.omega_phi * t,
                               self.magnitude)


@dataclass(frozen=True)
class Oscillation:
    amplitude: float
    angular_frequency: float
    phase: float = 0.0
    bias: float = 0.0

    def at(self, t: float) -> float:
        if not all(map(math.isfinite, (self.amplitude, self.angular_frequency,
                                       self.phase, self.bias, t))):
            raise ValueError("oscillation parameters and time must be finite")
        return self.bias + self.amplitude * math.cos(self.angular_frequency * t + self.phase)


def _rodrigues(vector: Vec3, angular_velocity: Vec3, dt: float) -> Vec3:
    speed = _norm(angular_velocity)
    angle = speed * dt
    if speed == 0.0 or angle == 0.0:
        return vector
    axis = _scale(1.0 / speed, angular_velocity)
    c, s = math.cos(angle), math.sin(angle)
    return _add(_add(_scale(c, vector), _scale(s, _cross(axis, vector))),
                _scale((1.0 - c) * _dot(axis, vector), axis))


@dataclass(frozen=True)
class FusionState:
    time: float
    position: Vec3
    velocity: Vec3
    radial_rate: float
    branch: Branch
    rotation: Vec3
    horizon_coordinate: str


class FusionCore:
    """
    Coupled computational step:
      1) RK4 charged-particle/gravity dynamics with E/B/g vec3 fields.
      2) Rodrigues rotation driven by R(theta,phi,t).
      3) Signed radial scaling exp(S(t)*dt), with explicit expansion/contraction.
      4) Existing positive error_bound -> logarithmic horizon mapping.
    The radial/rotation coupling is a declared model layer, not a derived
    consequence of the Lorentz Hamiltonian.
    """
    def __init__(self, particle: Particle, fields: Fields, rotation: RotationField,
                 oscillation: Oscillation, error_bound: Decimal,
                 r_reference: Decimal = Decimal(0), r_s: Decimal = Decimal(1),
                 precision: int = 100, max_abs_exponent: float = 50.0,
                 fibonacci_index: int | None = None):
        if error_bound <= 0 or r_s <= 0 or precision < 20 or max_abs_exponent <= 0:
            raise ValueError("positive error_bound/r_s/max_abs_exponent and precision>=20 required")
        self.particle, self.fields = particle, fields
        self.rotation, self.oscillation = rotation, oscillation
        if fibonacci_index is not None and fibonacci_index < 1:
            raise ValueError("fibonacci_index must be >= 1")
        self.fibonacci_index = fibonacci_index
        self.error_bound = (golden_residual(fibonacci_index, precision).magnitude
                            if fibonacci_index is not None else error_bound)
        self.r_reference, self.r_s = r_reference, r_s
        self.precision, self.max_abs_exponent = precision, max_abs_exponent
        self.state = FusionState(0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                                 0.0, "STATIC", rotation.at(0.0),
                                 str(error_horizon_coordinate(error_bound, r_reference, r_s, precision)))

    def step(self, position: Vec3, velocity: Vec3, t: float, dt: float) -> FusionState:
        p, v = _finite_vec(position, "position"), _finite_vec(velocity, "velocity")
        if not all(map(math.isfinite, (t, dt))) or dt <= 0:
            raise ValueError("time finite and dt strictly positive required")
        radial_rate = self.oscillation.at(t)
        branch: Branch = "EXPANSION" if radial_rate > 0 else ("CONTRACTION" if radial_rate < 0 else "STATIC")
        exponent = radial_rate * dt
        if abs(exponent) > self.max_abs_exponent:
            raise OverflowError("radial scaling exceeds configured exponent safety bound")
        # Integrate physical fields first; preserve their native vector contribution.
        x1, v1 = rk4_trajectory_step(p, v, dt, self.particle, self.fields)
        rvec = self.rotation.at(t + 0.5 * dt)
        rotated = _rodrigues(x1, rvec, dt)
        radial_factor = math.exp(exponent)
        final_position = _scale(radial_factor, rotated)
        if self.fibonacci_index is not None:
            self.fibonacci_index += 1
            self.error_bound = golden_residual(self.fibonacci_index, self.precision).magnitude
        self.state = FusionState(
            t + dt, final_position, v1, radial_rate, branch, rvec,
            str(error_horizon_coordinate(self.error_bound, self.r_reference,
                                          self.r_s, self.precision)))
        return self.state


def gaussian_erf_via_gamma(x: float) -> float:
    """Cross-check identity erf(x)=sign(x)*P(1/2,x^2)."""
    if not math.isfinite(x):
        raise ValueError("x must be finite")
    if x == 0:
        return 0.0
    return math.copysign(regularized_gamma_p(0.5, x * x), x)


def fusion_self_check() -> dict[str, bool]:
    # Use deliberately independent representations for the erf identity.
    e = 0.75
    gamma_match = abs(gaussian_erf_via_gamma(e) - math.erf(e)) < 1e-12
    inverse_match = abs(inverse_erfc(math.erfc(e)) - e) < 1e-10
    beta_midpoint = abs(regularized_beta_i(2.0, 2.0, 0.5) - 0.5) < 1e-12
    gamma_half = abs(regularized_gamma_p(0.5, 1.0) - math.erf(1.0)) < 1e-12
    hyper_zero = abs(confluent_hypergeometric_1f1(1.0, 2.0, 0.0) - 1.0) < 1e-14
    field = FusionCore(Particle(1.0, 1.0), Fields(electric=(1, 0, 0)),
                       RotationField(math.pi / 2, 0, magnitude=0.0),
                       Oscillation(0.2, 0.0), Decimal("0.1"))
    state = field.step((1, 0, 0), (0, 0, 0), 0.0, 0.1)
    expansion = state.branch == "EXPANSION" and state.position[0] > 1.0
    contracting = FusionCore(Particle(1.0), Fields(),
                             RotationField(0, 0, magnitude=0.0),
                             Oscillation(0.2, 0.0, phase=math.pi),
                             Decimal("0.1"))
    contracted = contracting.step((1, 0, 0), (0, 0, 0), 0.0, 0.1)
    contraction = contracted.branch == "CONTRACTION" and contracted.position[0] < 1.0
    return {"erf_gamma_identity": gamma_match, "inverse_erfc_roundtrip": inverse_match,
            "regularized_beta_symmetry": beta_midpoint, "gamma_half_identity": gamma_half,
            "hypergeometric_zero": hyper_zero, "signed_expansion_branch": expansion,
            "signed_contraction_branch": contraction}


if __name__ == "__main__":
    results = fusion_self_check()
    for name, passed in results.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    if not all(results.values()):
        raise SystemExit(1)
    print("HCCGN_FUSION_SELF_CHECK=PASS")
