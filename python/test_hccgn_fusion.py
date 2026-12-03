"""Regression tests for the additive HCCGN Fusion Core."""
import math
import unittest
from decimal import Decimal

from hccgn_fusion import (
    FusionCore, Oscillation, RotationField, erf_series, erfc_asymptotic,
    erfc_bridge, inverse_erfc, regularized_gamma_p, regularized_gamma_q,
    regularized_beta_i, confluent_hypergeometric_1f1,
    gaussian_erf_via_gamma,
)
from hccgn_core import Fields, Particle, error_horizon_coordinate


class SpecialFunctionTests(unittest.TestCase):
    def test_erf_maclaurin_matches_libm(self):
        for x in (-1.0, -0.5, 0.0, 0.5, 1.0):
            self.assertAlmostEqual(erf_series(x), math.erf(x), places=13)

    def test_erfc_bridge_is_bounded_for_positive_inputs(self):
        for x in (0.0, 0.5, 2.0, 8.0, 12.0):
            result = erfc_bridge(x)
            self.assertGreaterEqual(result.value, 0.0)
            self.assertLessEqual(result.value, 1.0)
            self.assertAlmostEqual(result.value, math.erfc(x), delta=1e-12)

    def test_erfc_asymptotic_positive_tail(self):
        self.assertAlmostEqual(erfc_asymptotic(8.0), math.erfc(8.0), delta=1e-30)

    def test_inverse_erfc_roundtrip(self):
        for x in (-1.0, -0.25, 0.0, 0.75, 2.0):
            self.assertAlmostEqual(inverse_erfc(math.erfc(x)), x, delta=1e-10)

    def test_gamma_complement_and_erf_identity(self):
        for x in (0.1, 0.5, 1.0, 3.0):
            p = regularized_gamma_p(0.5, x*x)
            q = regularized_gamma_q(0.5, x*x)
            self.assertAlmostEqual(p + q, 1.0, places=12)
            self.assertAlmostEqual(gaussian_erf_via_gamma(x), math.erf(x), delta=1e-12)

    def test_beta_symmetry(self):
        self.assertAlmostEqual(regularized_beta_i(2.0, 2.0, 0.5), 0.5, places=12)
        self.assertAlmostEqual(regularized_beta_i(2.0, 3.0, 1.0), 1.0, places=12)

    def test_confluent_hypergeometric_special_values(self):
        self.assertEqual(confluent_hypergeometric_1f1(1.0, 2.0, 0.0), 1.0)
        self.assertAlmostEqual(confluent_hypergeometric_1f1(1.0, 2.0, 1.0),
                               math.e - 1.0, places=12)

    def test_domains_are_enforced(self):
        with self.assertRaises(ValueError):
            inverse_erfc(0.0)
        with self.assertRaises(ValueError):
            regularized_gamma_p(0.0, 1.0)
        with self.assertRaises(ValueError):
            regularized_beta_i(1.0, 1.0, 1.1)


class FusionTests(unittest.TestCase):
    def test_horizon_offset_preserves_direct_error_bound_mapping(self):
        error = Decimal("0.125")
        expected = error_horizon_coordinate(error, Decimal("4"), Decimal("2"))
        core = FusionCore(Particle(1.0), Fields(), RotationField(0, 0, magnitude=0),
                          Oscillation(0, 0), error, Decimal("4"), Decimal("2"))
        self.assertEqual(Decimal(core.state.horizon_coordinate), expected)

    def test_nonnegative_oscillation_expands(self):
        core = FusionCore(Particle(1.0), Fields(), RotationField(0, 0, magnitude=0),
                          Oscillation(0.2, 0), Decimal("0.1"))
        state = core.step((1, 0, 0), (0, 0, 0), 0, 0.1)
        self.assertEqual(state.branch, "EXPANSION")
        self.assertGreater(state.position[0], 1.0)

    def test_negative_oscillation_contracts(self):
        core = FusionCore(Particle(1.0), Fields(), RotationField(0, 0, magnitude=0),
                          Oscillation(0.2, 0, phase=math.pi), Decimal("0.1"))
        state = core.step((1, 0, 0), (0, 0, 0), 0, 0.1)
        self.assertEqual(state.branch, "CONTRACTION")
        self.assertLess(state.position[0], 1.0)

    def test_electric_vec3_is_consumed(self):
        core = FusionCore(Particle(1.0, 1.0), Fields(electric=(1, 0, 0)),
                          RotationField(0, 0, magnitude=0), Oscillation(0, 0),
                          Decimal("0.1"))
        state = core.step((0, 0, 0), (0, 0, 0), 0, 0.1)
        self.assertGreater(state.velocity[0], 0.0)

    def test_fibonacci_residual_drives_horizon_offset_each_tick(self):
        core = FusionCore(Particle(1.0), Fields(), RotationField(0, 0, magnitude=0),
                          Oscillation(0, 0), Decimal("0.1"),
                          r_reference=Decimal("2"), r_s=Decimal("3"),
                          fibonacci_index=5)
        first = core.step((1, 0, 0), (0, 0, 0), 0, 0.01)
        self.assertEqual(core.fibonacci_index, 6)
        self.assertEqual(Decimal(first.horizon_coordinate),
                         error_horizon_coordinate(core.error_bound, Decimal("2"), Decimal("3")))

    def test_radial_exponent_is_bounded(self):
        core = FusionCore(Particle(1.0), Fields(), RotationField(0, 0, magnitude=0),
                          Oscillation(1000, 0), Decimal("0.1"), max_abs_exponent=1)
        with self.assertRaises(OverflowError):
            core.step((1, 0, 0), (0, 0, 0), 0, 1)


if __name__ == "__main__":
    unittest.main()
