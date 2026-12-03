"""Regression tests for HCCGN Pulloop Python core (stdlib unittest)."""

import unittest
from decimal import Decimal

from hccgn_core import (
    AppendOnlyReceiptLedger,
    Fields,
    GeometryTransform,
    Particle,
    Pulloop,
    canonical_hamiltonian,
    error_horizon_coordinate,
    four_lane_round_trip,
    golden_residual,
    launch_trajectories,
    rk4_trajectory_step,
    schwarzschild_tortoise_radius,
)


class GoldenMathTests(unittest.TestCase):
    def test_fibonacci_pair_and_alternating_polarity(self):
        expected = [(1, 0), (1, 1), (2, 1), (3, 2), (5, 3)]
        from hccgn_core import fibonacci_pair
        self.assertEqual([fibonacci_pair(n) for n in range(1, 6)], expected)
        self.assertEqual([golden_residual(n).polarity for n in range(1, 5)],
                         [-1, 1, -1, 1])

    def test_residual_decreases(self):
        values = [golden_residual(n, 80).magnitude for n in range(1, 12)]
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])))

    def test_error_horizon_mapping_and_domain(self):
        value = error_horizon_coordinate(Decimal("0.1"), Decimal("2"), Decimal("3"))
        self.assertLess(value, Decimal(2))
        with self.assertRaises(ValueError):
            error_horizon_coordinate(Decimal(0))

    def test_physical_tortoise_domain(self):
        self.assertAlmostEqual(schwarzschild_tortoise_radius(2.0, 1.0),
                               2.0 + math.log(1.0))
        with self.assertRaises(ValueError):
            schwarzschild_tortoise_radius(1.0, 1.0)


class GeometryTests(unittest.TestCase):
    def test_inversion_round_trip(self):
        transform = GeometryTransform((2, 1, 0), 3.0)
        point = (1.25, -2.5, 7.0)
        recovered = transform.inverse(transform.forward(point))
        for a, b in zip(point, recovered):
            self.assertAlmostEqual(a, b, places=10)

    def test_origin_is_rejected(self):
        with self.assertRaises(ValueError):
            GeometryTransform().forward((0, 0, 0))


class DynamicsTests(unittest.TestCase):
    def test_uniform_gravity_reference(self):
        x, v = rk4_trajectory_step(
            (0, 0, 0), (0, 0, 0), 0.1,
            Particle(1.0), Fields(gravity=(0, -9.81, 0))
        )
        self.assertAlmostEqual(v[1], -0.981, places=10)
        self.assertAlmostEqual(x[1], -0.04905, places=9)

    def test_magnetic_force_perpendicular_to_velocity(self):
        v = (1.0, 0.0, 0.0)
        _, v2 = rk4_trajectory_step(
            (0, 0, 0), v, 1e-4, Particle(1.0, 1.0),
            Fields(magnetic=(0, 0, 1.0))
        )
        self.assertAlmostEqual(sum(a*a for a in v2), 1.0, places=8)

    def test_hamiltonian_free_particle(self):
        h = canonical_hamiltonian(
            (0, 0, 0), (2, 0, 0), 2.0, 0.0, (0, 0, 0)
        )
        self.assertAlmostEqual(h, 1.0)


class PulloopTests(unittest.TestCase):
    def test_bounded_recursive_updates_and_receipts(self):
        loop = Pulloop(max_steps=3)
        states = loop.run(0.01, 3)
        self.assertEqual(len(states), 3)
        self.assertEqual(loop.state.step, 3)
        self.assertTrue(loop.ledger.verify())
        self.assertEqual(len(loop.ledger.records), 4)
        with self.assertRaises(RuntimeError):
            loop.tick(0.01)

    def test_receipt_tamper_is_detected(self):
        ledger = AppendOnlyReceiptLedger()
        ledger.append({"event": "a"})
        self.assertTrue(ledger.verify())
        ledger._records[0]["payload"] = {"event": "tampered"}
        self.assertFalse(ledger.verify())

    def test_four_lane_round_trip(self):
        result = four_lane_round_trip(lambda x: x + 7, lambda y: y - 7, 5, 12)
        self.assertTrue(result["source_round_trip_verified"])
        self.assertTrue(result["reverse_round_trip_verified"])

    def test_multiple_trajectories_share_origin_not_velocity(self):
        paths = launch_trajectories(
            [(1, 0, 0), (0, 1, 0)], Particle(1.0), Fields(), 0.1, 2
        )
        self.assertEqual(paths["trajectory_000"][0], (0, 0, 0))
        self.assertEqual(paths["trajectory_001"][0], (0, 0, 0))
        self.assertNotEqual(paths["trajectory_000"][-1],
                            paths["trajectory_001"][-1])


if __name__ == "__main__":
    import math
    unittest.main()
