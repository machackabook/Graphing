"""Tests for full canonical Hamilton equations."""
import math
import unittest

from hccgn_core import _add, _scale
from hccgn_hamiltonian import (
    CanonicalHamiltonianSystem, CanonicalState,
    uniform_electromagnetic_potentials,
)


class CanonicalHamiltonianTests(unittest.TestCase):
    def test_free_particle_hamilton_equations(self):
        potentials = uniform_electromagnetic_potentials()
        system = CanonicalHamiltonianSystem(2.0, 0.0, potentials)
        state = CanonicalState(0.0, (1.0, 2.0, 3.0), (4.0, 0.0, 0.0))
        rhs = system.rhs(state)
        self.assertEqual(rhs.position_rate, (2.0, 0.0, 0.0))
        self.assertEqual(rhs.momentum_rate, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(system.hamiltonian(state), 4.0)

    def test_electric_field_is_canonical_scalar_gradient(self):
        system = CanonicalHamiltonianSystem(
            1.0, 2.0,
            uniform_electromagnetic_potentials(electric_field=(3.0, 0.0, 0.0)))
        rhs = system.rhs(CanonicalState(0.0, (0, 0, 0), (0, 0, 0)))
        self.assertEqual(rhs.momentum_rate, (6.0, 0.0, 0.0))

    def test_gravity_potential_gradient(self):
        system = CanonicalHamiltonianSystem(
            2.0, 0.0,
            uniform_electromagnetic_potentials(gravitational_acceleration=(0, -9.81, 0)))
        rhs = system.rhs(CanonicalState(0.0, (0, 0, 0), (0, 0, 0)))
        self.assertAlmostEqual(rhs.momentum_rate[1], -19.62)

    def test_magnetic_field_generates_lorentz_acceleration(self):
        system = CanonicalHamiltonianSystem(
            1.0, 1.0,
            uniform_electromagnetic_potentials(magnetic_field=(0, 0, 1)))
        state0 = CanonicalState(0.0, (0, 0, 0), (1, 0, 0))
        state1 = system.rk4_step(state0, 1e-4)
        a1 = uniform_electromagnetic_potentials(magnetic_field=(0, 0, 1)).vector(
            state1.position, state1.time)
        mechanical_velocity = _scale(1.0, _add(state1.momentum, _scale(-1.0, a1)))
        self.assertAlmostEqual(mechanical_velocity[1], -1e-4, delta=1e-10)
        self.assertAlmostEqual(mechanical_velocity[0], 1.0, delta=1e-10)

    def test_time_reversal_small_step_round_trip(self):
        system = CanonicalHamiltonianSystem(
            1.0, 1.0,
            uniform_electromagnetic_potentials(
                electric_field=(0.2, -0.1, 0.0), magnetic_field=(0, 0, 0.3)))
        initial = CanonicalState(0.0, (0.1, -0.2, 0.0), (1.0, 0.5, 0.0))
        forward = system.rk4_step(initial, 1e-3)
        backward = system.rk4_step(forward, -1e-3)
        for a, b in zip((*initial.position, *initial.momentum),
                        (*backward.position, *backward.momentum)):
            self.assertAlmostEqual(a, b, delta=1e-11)

    def test_integrate_returns_initial_and_each_step(self):
        system = CanonicalHamiltonianSystem(
            1.0, 0.0, uniform_electromagnetic_potentials())
        states = system.integrate(CanonicalState(0, (0, 0, 0), (1, 0, 0)), 0.1, 4)
        self.assertEqual(len(states), 5)
        self.assertAlmostEqual(states[-1].position[0], 0.4)


if __name__ == "__main__":
    unittest.main()
