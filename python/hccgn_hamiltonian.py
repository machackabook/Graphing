#!/usr/bin/env python3
"""
[SS][TDOC-HCCGN-CANONICAL-HAMILTONIAN-v1.0.0]

Full canonical Hamilton equations for
 H(x,p,t) = |p - q A(x,t)|^2/(2m) + q Phi(x,t) + m Phi_g(x,t).

Conventions:
- x and p are canonical position and momentum.
- A is a vector potential; Phi is electric scalar potential;
  Phi_g is gravitational potential per unit mass.
- grad_A[j][i] = partial A_j / partial x_i.
- All potentials and gradients are caller-supplied. No field is fabricated.
- Classical RK4 integrates the canonical ODE but is not symplectic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from hccgn_core import Vec3, _add, _dot, _finite_vec, _scale

ScalarPotential = Callable[[Vec3, float], float]
VectorPotential = Callable[[Vec3, float], Vec3]
ScalarGradient = Callable[[Vec3, float], Vec3]
VectorPotentialJacobian = Callable[[Vec3, float], tuple[Vec3, Vec3, Vec3]]


@dataclass(frozen=True)
class CanonicalPotentials:
    vector: VectorPotential
    electric_scalar: ScalarPotential
    gravitational_scalar: ScalarPotential
    vector_jacobian: VectorPotentialJacobian
    electric_gradient: ScalarGradient
    gravitational_gradient: ScalarGradient

    def evaluate(self, x: Vec3, t: float) -> tuple[Vec3, float, float]:
        a = _finite_vec(self.vector(x, t), "vector potential A")
        phi = float(self.electric_scalar(x, t))
        phi_g = float(self.gravitational_scalar(x, t))
        if not all(map(math.isfinite, (phi, phi_g))):
            raise ValueError("scalar potentials must be finite")
        return a, phi, phi_g


@dataclass(frozen=True)
class CanonicalState:
    time: float
    position: Vec3
    momentum: Vec3


@dataclass(frozen=True)
class CanonicalDerivative:
    position_rate: Vec3
    momentum_rate: Vec3


class CanonicalHamiltonianSystem:
    """Canonical Hamiltonian flow with analytic caller-provided potential gradients."""

    def __init__(self, mass: float, charge: float, potentials: CanonicalPotentials):
        if not math.isfinite(mass) or mass <= 0 or not math.isfinite(charge):
            raise ValueError("mass must be finite and positive; charge finite")
        self.mass = mass
        self.charge = charge
        self.potentials = potentials

    def hamiltonian(self, state: CanonicalState) -> float:
        x = _finite_vec(state.position, "canonical position")
        p = _finite_vec(state.momentum, "canonical momentum")
        if not math.isfinite(state.time):
            raise ValueError("time must be finite")
        a, phi, phi_g = self.potentials.evaluate(x, state.time)
        mechanical = _add(p, _scale(-self.charge, a))
        value = (_dot(mechanical, mechanical) / (2.0 * self.mass)
                 + self.charge * phi + self.mass * phi_g)
        if not math.isfinite(value):
            raise OverflowError("Hamiltonian evaluation is not finite")
        return value

    def rhs(self, state: CanonicalState) -> CanonicalDerivative:
        """
        qdot_i = partial H / partial p_i = (p_i-q A_i)/m

        pdot_i = -partial H / partial q_i
               = (q/m) sum_j (p_j-q A_j) partial_i A_j
                 - q partial_i Phi - m partial_i Phi_g
        """
        x = _finite_vec(state.position, "canonical position")
        p = _finite_vec(state.momentum, "canonical momentum")
        if not math.isfinite(state.time):
            raise ValueError("time must be finite")
        a, _, _ = self.potentials.evaluate(x, state.time)
        mechanical = _add(p, _scale(-self.charge, a))
        velocity = _scale(1.0 / self.mass, mechanical)

        jacobian = self.potentials.vector_jacobian(x, state.time)
        if len(jacobian) != 3:
            raise ValueError("vector-potential Jacobian must be 3x3")
        rows = tuple(_finite_vec(row, "vector-potential Jacobian row") for row in jacobian)
        grad_phi = _finite_vec(self.potentials.electric_gradient(x, state.time),
                               "electric potential gradient")
        grad_phi_g = _finite_vec(self.potentials.gravitational_gradient(x, state.time),
                                 "gravitational potential gradient")

        # jacobian[j][i] = d A_j / d x_i
        momentum_rate = []
        for i in range(3):
            magnetic_canonical_term = sum(mechanical[j] * rows[j][i] for j in range(3))
            rate = ((self.charge / self.mass) * magnetic_canonical_term
                    - self.charge * grad_phi[i]
                    - self.mass * grad_phi_g[i])
            if not math.isfinite(rate):
                raise OverflowError("canonical momentum derivative is not finite")
            momentum_rate.append(rate)
        return CanonicalDerivative(velocity, tuple(momentum_rate))

    def rk4_step(self, state: CanonicalState, dt: float) -> CanonicalState:
        """Classical fourth-order integration of canonical equations (not symplectic)."""
        if not math.isfinite(dt) or dt == 0:
            raise ValueError("dt must be finite and nonzero")

        def shifted(s: CanonicalState, k: CanonicalDerivative, factor: float) -> CanonicalState:
            return CanonicalState(
                s.time + factor * dt,
                _add(s.position, _scale(factor * dt, k.position_rate)),
                _add(s.momentum, _scale(factor * dt, k.momentum_rate)),
            )

        def combine(k1: CanonicalDerivative, k2: CanonicalDerivative,
                    k3: CanonicalDerivative, k4: CanonicalDerivative) -> CanonicalDerivative:
            def weighted(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Vec3:
                return _scale(dt / 6.0, _add(_add(a, _scale(2.0, b)),
                                              _add(_scale(2.0, c), d)))
            return CanonicalDerivative(
                weighted(k1.position_rate, k2.position_rate,
                         k3.position_rate, k4.position_rate),
                weighted(k1.momentum_rate, k2.momentum_rate,
                         k3.momentum_rate, k4.momentum_rate),
            )

        k1 = self.rhs(state)
        k2 = self.rhs(shifted(state, k1, 0.5))
        k3 = self.rhs(shifted(state, k2, 0.5))
        k4 = self.rhs(shifted(state, k3, 1.0))
        delta = combine(k1, k2, k3, k4)
        result = CanonicalState(
            state.time + dt,
            _add(state.position, delta.position_rate),
            _add(state.momentum, delta.momentum_rate),
        )
        if not all(math.isfinite(v) for v in (*result.position, *result.momentum)):
            raise OverflowError("canonical RK4 step produced a non-finite state")
        return result

    def integrate(self, initial: CanonicalState, dt: float, steps: int) -> tuple[CanonicalState, ...]:
        if not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        states = [initial]
        current = initial
        for _ in range(steps):
            current = self.rk4_step(current, dt)
            states.append(current)
        return tuple(states)


def uniform_electromagnetic_potentials(
    electric_field: Vec3 = (0.0, 0.0, 0.0),
    magnetic_field: Vec3 = (0.0, 0.0, 0.0),
    gravitational_acceleration: Vec3 = (0.0, 0.0, 0.0),
) -> CanonicalPotentials:
    """
    Build one explicit gauge for uniform static fields:
      A(x) = 1/2 B x x  (symmetric gauge)
      Phi(x) = -E dot x
      Phi_g(x) = -g dot x
    The returned potentials are a convenience constructor, not a unique gauge.
    """
    e = _finite_vec(electric_field, "electric field")
    b = _finite_vec(magnetic_field, "magnetic field")
    g = _finite_vec(gravitational_acceleration, "gravitational acceleration")

    def vector(x: Vec3, t: float) -> Vec3:
        return (0.5 * (b[1] * x[2] - b[2] * x[1]),
                0.5 * (b[2] * x[0] - b[0] * x[2]),
                0.5 * (b[0] * x[1] - b[1] * x[0]))

    def jacobian(x: Vec3, t: float) -> tuple[Vec3, Vec3, Vec3]:
        # Rows correspond to A_x, A_y, A_z; columns to x, y, z.
        return ((0.0, -0.5 * b[2], 0.5 * b[1]),
                (0.5 * b[2], 0.0, -0.5 * b[0]),
                (-0.5 * b[1], 0.5 * b[0], 0.0))

    return CanonicalPotentials(
        vector=vector,
        electric_scalar=lambda x, t: -_dot(e, x),
        gravitational_scalar=lambda x, t: -_dot(g, x),
        vector_jacobian=jacobian,
        electric_gradient=lambda x, t: _scale(-1.0, e),
        gravitational_gradient=lambda x, t: _scale(-1.0, g),
    )
