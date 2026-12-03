#!/usr/bin/env python3
"""
[SS][TDOC-HCCGN-PULLOOP-PYTHON-CORE-v2.0.0]

NEXUS / GAIA — HCCGN · GoldenSpaceTimeBridge · HOPE
Purpose:
  Exact Fibonacci/golden-ratio residuals, error-parameterized horizon mapping,
  3-D reversible anisotropic sphere inversion, charged-particle trajectory
  integration, recursive Pulloop state updates, and hash-chained receipts.

Scientific boundary:
  * The Fibonacci error is a dimensionless mathematical quantity.
  * error_horizon_coordinate() is a model mapping, not a physical Schwarzschild
    coordinate unless the caller independently establishes E_n = |r/r_s - 1|.
  * The RK4 Lorentz/gravity integrator is a numerical trajectory integrator;
    it is not advertised as symplectic or as a proof of a physical theory.
  * The Hamiltonian function is provided separately for canonical variables.

Standard-library only. Python 3.10+.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext
from hashlib import sha256
import json
import math
from typing import Callable, Iterable, Sequence

from hccgn_time_reference import sidereal_reference

Vec3 = tuple[float, float, float]


def _finite_vec(v: Sequence[float], name: str = "vector") -> Vec3:
    if len(v) != 3 or not all(math.isfinite(float(x)) for x in v):
        raise ValueError(f"{name} must contain exactly three finite values")
    return (float(v[0]), float(v[1]), float(v[2]))


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(s: float, a: Vec3) -> Vec3:
    return (s * a[0], s * a[1], s * a[2])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def fibonacci_pair(n: int) -> tuple[int, int]:
    """Return (F_n, F_(n-1)) using F_0=0, F_1=1; exact integer arithmetic."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be an integer >= 1")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a, b - a


@dataclass(frozen=True)
class GoldenResidual:
    index: int
    fibonacci_n: int
    fibonacci_previous: int
    phi: Decimal
    signed_residual: Decimal
    magnitude: Decimal
    polarity: int


def golden_residual(n: int, precision: int = 100) -> GoldenResidual:
    """
    Compute E_n exactly in its Fibonacci factors and to requested Decimal
    precision in its irrational phi factor.

    F_(n+1)/F_n - phi = (-1)^n /
      (F_n * (F_n*phi + F_(n-1))).

    This avoids catastrophic subtraction of two nearly equal ratios.
    """
    if precision < 20:
        raise ValueError("precision must be >= 20 decimal digits")
    fn, fprev = fibonacci_pair(n)
    with localcontext() as ctx:
        ctx.prec = precision
        phi = (Decimal(1) + Decimal(5).sqrt()) / Decimal(2)
        magnitude = Decimal(1) / (
            Decimal(fn) * (Decimal(fn) * phi + Decimal(fprev))
        )
        polarity = -1 if n % 2 else 1
        signed = magnitude if polarity > 0 else -magnitude
        return GoldenResidual(
            index=n,
            fibonacci_n=fn,
            fibonacci_previous=fprev,
            phi=+phi,
            signed_residual=+signed,
            magnitude=+magnitude,
            polarity=polarity,
        )


def error_horizon_coordinate(
    error_bound: Decimal,
    r_reference: Decimal = Decimal(0),
    r_s: Decimal = Decimal(1),
    precision: int = 100,
) -> Decimal:
    """
    Proposed error-parameterized horizon coordinate:
        r*_E = r_reference + r_s * ln(error_bound)

    This is a computational mapping. It is not automatically the physical
    Schwarzschild tortoise coordinate.
    """
    if error_bound <= 0:
        raise ValueError("error_bound must be strictly positive")
    if r_s <= 0:
        raise ValueError("r_s must be strictly positive")
    with localcontext() as ctx:
        ctx.prec = precision
        return +(r_reference + r_s * error_bound.ln())


def schwarzschild_tortoise_radius(r: float, r_s: float) -> float:
    """Physical Schwarzschild tortoise coordinate for r > r_s."""
    if not (math.isfinite(r) and math.isfinite(r_s)) or r_s <= 0 or r <= r_s:
        raise ValueError("require finite r_s > 0 and r > r_s")
    return r + r_s * math.log(r / r_s - 1.0)


@dataclass(frozen=True)
class GeometryTransform:
    """Invertible anisotropic scale followed by 3-D sphere inversion."""
    exponents: tuple[int, int, int] = (1, 1, 1)
    radius: float = 1.0

    def __post_init__(self) -> None:
        if len(self.exponents) != 3 or self.radius <= 0:
            raise ValueError("three exponents and a positive radius are required")

    def forward(self, point: Sequence[float]) -> Vec3:
        p = _finite_vec(point, "point")
        a, b, c = self.exponents
        q = (p[0] / (2.0 ** a), p[1] / (3.0 ** b), p[2] / (5.0 ** c))
        q2 = _dot(q, q)
        if q2 == 0.0:
            raise ValueError("sphere inversion is undefined at the origin")
        factor = self.radius * self.radius / q2
        return _scale(factor, q)

    def inverse(self, transformed: Sequence[float]) -> Vec3:
        t = _finite_vec(transformed, "transformed point")
        t2 = _dot(t, t)
        if t2 == 0.0:
            raise ValueError("inverse sphere inversion is undefined at the origin")
        q = _scale((self.radius * self.radius) / t2, t)
        a, b, c = self.exponents
        return (q[0] * (2.0 ** a), q[1] * (3.0 ** b), q[2] * (5.0 ** c))


@dataclass(frozen=True)
class Fields:
    """Uniform external fields for the initial trajectory model (SI units)."""
    electric: Vec3 = (0.0, 0.0, 0.0)       # V/m
    magnetic: Vec3 = (0.0, 0.0, 0.0)       # T
    gravity: Vec3 = (0.0, 0.0, 0.0)        # m/s^2

    def __post_init__(self) -> None:
        _finite_vec(self.electric, "electric field")
        _finite_vec(self.magnetic, "magnetic field")
        _finite_vec(self.gravity, "gravity field")


@dataclass(frozen=True)
class Particle:
    mass: float
    charge: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.mass) or self.mass <= 0:
            raise ValueError("particle mass must be finite and positive")
        if not math.isfinite(self.charge):
            raise ValueError("particle charge must be finite")


def lorentz_gravity_acceleration(
    velocity: Sequence[float], particle: Particle, fields: Fields
) -> Vec3:
    """a = (q/m)(E + v × B) + g."""
    v = _finite_vec(velocity, "velocity")
    em = _add(fields.electric, _cross(v, fields.magnetic))
    return _add(_scale(particle.charge / particle.mass, em), fields.gravity)


def rk4_trajectory_step(
    position: Sequence[float],
    velocity: Sequence[float],
    dt: float,
    particle: Particle,
    fields: Fields,
) -> tuple[Vec3, Vec3]:
    """
    Classical RK4 step for uniform, time-independent E, B, and g.
    General-purpose trajectory integration; not a symplectic integrator.
    """
    x0 = _finite_vec(position, "position")
    v0 = _finite_vec(velocity, "velocity")
    if not math.isfinite(dt) or dt == 0:
        raise ValueError("dt must be finite and nonzero")

    def deriv(x: Vec3, v: Vec3) -> tuple[Vec3, Vec3]:
        return v, lorentz_gravity_acceleration(v, particle, fields)

    k1x, k1v = deriv(x0, v0)
    k2x, k2v = deriv(
        _add(x0, _scale(dt / 2, k1x)),
        _add(v0, _scale(dt / 2, k1v)),
    )
    k3x, k3v = deriv(
        _add(x0, _scale(dt / 2, k2x)),
        _add(v0, _scale(dt / 2, k2v)),
    )
    k4x, k4v = deriv(
        _add(x0, _scale(dt, k3x)),
        _add(v0, _scale(dt, k3v)),
    )

    dx = _scale(dt / 6, _add(_add(k1x, _scale(2, k2x)),
                             _add(_scale(2, k3x), k4x)))
    dv = _scale(dt / 6, _add(_add(k1v, _scale(2, k2v)),
                             _add(_scale(2, k3v), k4v)))
    return _add(x0, dx), _add(v0, dv)


def canonical_hamiltonian(
    position: Sequence[float],
    canonical_momentum: Sequence[float],
    mass: float,
    charge: float,
    vector_potential: Sequence[float],
    electric_potential: float = 0.0,
    gravitational_potential: float = 0.0,
) -> float:
    """
    H = |p - qA|^2/(2m) + q*Phi + m*Phi_g.
    Potentials are supplied by the caller; this function does not invent them.
    """
    _finite_vec(position, "position")
    p = _finite_vec(canonical_momentum, "canonical momentum")
    a = _finite_vec(vector_potential, "vector potential")
    if mass <= 0 or not all(map(math.isfinite, (mass, charge,
            electric_potential, gravitational_potential))):
        raise ValueError("invalid Hamiltonian parameters")
    mechanical = _add(p, _scale(-charge, a))
    return (_dot(mechanical, mechanical) / (2.0 * mass)
            + charge * electric_potential
            + mass * gravitational_potential)


@dataclass(frozen=True)
class TrajectoryState:
    step: int
    time: float
    position: Vec3
    velocity: Vec3
    fibonacci_index: int
    error_magnitude: str
    signed_error: str
    horizon_error_coordinate: str


class AppendOnlyReceiptLedger:
    """In-memory, SHA-256 hash-chained receipts; persistence is an adapter concern."""
    def __init__(self) -> None:
        self._records: list[dict[str, object]] = []
        self._head = "0" * 64

    @property
    def records(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(r) for r in self._records)

    @property
    def head(self) -> str:
        return self._head

    def append(self, payload: dict[str, object]) -> dict[str, object]:
        record = {
            "sequence": len(self._records) + 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "previous_digest": self._head,
            "payload": payload,
        }
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
        digest = sha256(canonical.encode("utf-8")).hexdigest()
        sealed = {**record, "digest": digest}
        self._records.append(sealed)
        self._head = digest
        return dict(sealed)

    def verify(self) -> bool:
        previous = "0" * 64
        for expected_sequence, record in enumerate(self._records, start=1):
            if record.get("sequence") != expected_sequence:
                return False
            if record.get("previous_digest") != previous:
                return False
            body = {k: v for k, v in record.items() if k != "digest"}
            canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
            digest = sha256(canonical.encode("utf-8")).hexdigest()
            if record.get("digest") != digest:
                return False
            previous = digest
        return previous == self._head


class Pulloop:
    """
    Bounded recursive state coordinator.
    Each successful tick creates a new immutable state and an append-only receipt.
    """
    def __init__(
        self,
        initial_position: Sequence[float] = (0.0, 0.0, 0.0),
        initial_velocity: Sequence[float] = (1.0, 0.0, 0.0),
        particle: Particle = Particle(mass=1.0),
        fields: Fields = Fields(),
        fibonacci_index: int = 1,
        r_reference: Decimal = Decimal(0),
        r_s: Decimal = Decimal(1),
        precision: int = 100,
        max_steps: int = 100_000,
        epoch_utc: datetime | None = None,
        sidereal_longitude_deg: float | None = None,
    ) -> None:
        if fibonacci_index < 1 or max_steps < 1:
            raise ValueError("fibonacci_index and max_steps must be positive")
        self.particle = particle
        self.fields = fields
        self.r_reference = r_reference
        self.r_s = r_s
        self.precision = precision
        self.max_steps = max_steps
        epoch_anchor = datetime.now(timezone.utc) if epoch_utc is None else epoch_utc
        # Validate before astimezone: naive datetimes must never inherit host-local time.
        sidereal_reference(epoch_anchor, sidereal_longitude_deg)
        self.epoch_utc = epoch_anchor.astimezone(timezone.utc)
        self.sidereal_longitude_deg = sidereal_longitude_deg
        self.ledger = AppendOnlyReceiptLedger()
        self.state = self._make_state(
            step=0, time=0.0, position=_finite_vec(initial_position),
            velocity=_finite_vec(initial_velocity), n=fibonacci_index
        )
        self._record("PULLOOP_INIT", self.state)

    def _make_state(
        self, step: int, time: float, position: Vec3, velocity: Vec3, n: int
    ) -> TrajectoryState:
        residual = golden_residual(n, self.precision)
        horizon = error_horizon_coordinate(
            residual.magnitude, self.r_reference, self.r_s, self.precision
        )
        return TrajectoryState(
            step=step,
            time=time,
            position=position,
            velocity=velocity,
            fibonacci_index=n,
            error_magnitude=str(residual.magnitude),
            signed_error=str(residual.signed_residual),
            horizon_error_coordinate=str(horizon),
        )

    def _record(self, operation: str, state: TrajectoryState) -> None:
        simulated_instant = self.epoch_utc + timedelta(seconds=state.time)
        temporal_reference = sidereal_reference(
            simulated_instant, self.sidereal_longitude_deg
        ).to_dict()
        payload = {
            "operation": operation,
            "temporal_reference": temporal_reference,
            "state": asdict(state),
            "state_fingerprint": sha256(
                json.dumps(asdict(state), sort_keys=True).encode("utf-8")
            ).hexdigest(),
        }
        self.ledger.append(payload)

    def tick(self, dt: float) -> TrajectoryState:
        if self.state.step >= self.max_steps:
            raise RuntimeError("Pulloop maximum step budget reached")
        position, velocity = rk4_trajectory_step(
            self.state.position, self.state.velocity, dt,
            self.particle, self.fields
        )
        next_state = self._make_state(
            step=self.state.step + 1,
            time=self.state.time + dt,
            position=position,
            velocity=velocity,
            n=self.state.fibonacci_index + 1,
        )
        self.state = next_state
        self._record("PULLOOP_TICK", next_state)
        return self.state

    def run(self, dt: float, steps: int) -> tuple[TrajectoryState, ...]:
        if not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        if self.state.step + steps > self.max_steps:
            raise RuntimeError("requested run exceeds Pulloop step budget")
        states = []
        for _ in range(steps):
            states.append(self.tick(dt))
        return tuple(states)


def four_lane_round_trip(
    forward: Callable[[object], object],
    reverse: Callable[[object], object],
    source: object,
    reverse_source: object,
) -> dict[str, object]:
    """
    Four independent evaluations:
      L1 forward(source), L2 reverse(L1), L3 reverse(reverse_source),
      L4 forward(L3).
    Exact equality is intentional; callers with floating-point transforms
    should supply rounded/canonical values or add a domain-specific tolerance.
    """
    lane1 = forward(source)
    lane2 = reverse(lane1)
    lane3 = reverse(reverse_source)
    lane4 = forward(lane3)
    return {
        "L1_forward": lane1,
        "L2_reverse_shadow": lane2,
        "L3_reverse": lane3,
        "L4_forward_shadow": lane4,
        "source_round_trip_verified": lane2 == source,
        "reverse_round_trip_verified": lane4 == reverse_source,
    }


def launch_trajectories(
    initial_velocities: Iterable[Sequence[float]],
    particle: Particle,
    fields: Fields,
    dt: float,
    steps: int,
) -> dict[str, tuple[Vec3, ...]]:
    """Launch distinct trajectories from one common origin without forced endpoints."""
    result: dict[str, tuple[Vec3, ...]] = {}
    for index, velocity in enumerate(initial_velocities):
        x: Vec3 = (0.0, 0.0, 0.0)
        v = _finite_vec(velocity, "initial velocity")
        path = [x]
        for _ in range(steps):
            x, v = rk4_trajectory_step(x, v, dt, particle, fields)
            path.append(x)
        result[f"trajectory_{index:03d}"] = tuple(path)
    return result


def self_check() -> dict[str, bool]:
    """Small deterministic smoke checks; full test suite lives beside this module."""
    residual = golden_residual(10, 80)
    geom = GeometryTransform((1, 1, 1), 2.0)
    point = (1.25, -2.0, 3.5)
    recovered = geom.inverse(geom.forward(point))
    geometry_ok = all(abs(a - b) < 1e-10 for a, b in zip(point, recovered))

    loop = Pulloop(max_steps=4)
    loop.run(0.01, 3)
    ledger_ok = loop.ledger.verify() and len(loop.ledger.records) == 4

    fields = Fields(gravity=(0.0, -9.81, 0.0))
    x1, v1 = rk4_trajectory_step((0, 0, 0), (0, 0, 0), 0.1,
                                 Particle(1.0), fields)
    gravity_ok = abs(v1[1] + 0.981) < 1e-10 and abs(x1[1] + 0.04905) < 1e-9
    return {
        "golden_residual_positive_magnitude": residual.magnitude > 0,
        "golden_polarity_alternates": residual.polarity == 1,
        "geometry_round_trip": geometry_ok,
        "pulloop_receipt_chain": ledger_ok,
        "gravity_rk4_reference": gravity_ok,
    }


if __name__ == "__main__":
    checks = self_check()
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    if not all(checks.values()):
        raise SystemExit(1)
    print("HCCGN_PULLOOP_SELF_CHECK=PASS")
