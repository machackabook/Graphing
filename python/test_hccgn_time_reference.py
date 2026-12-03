"""Regression tests for the HCCGN temporal/rotational reference layer."""

import math
import unittest
from datetime import datetime, timedelta, timezone

from hccgn_core import Pulloop
from hccgn_time_reference import (
    rotate_about_sidereal_z,
    sidereal_reference,
)


class SiderealReferenceTests(unittest.TestCase):
    def test_supplied_little_rock_reference_epoch(self):
        cst = timezone(timedelta(hours=-6))
        instant = datetime(2026, 12, 3, 4, 0, 0, tzinfo=cst)
        ref = sidereal_reference(instant, -92.2896)

        self.assertEqual(ref.utc_iso, "2026-12-03T10:00:00+00:00")
        self.assertEqual(ref.unix_timestamp, 1796292000)
        self.assertAlmostEqual(ref.julian_date, 2461377.9166666665, places=8)
        self.assertAlmostEqual(ref.modified_julian_date, 61377.4166666665, places=8)
        self.assertAlmostEqual(ref.gmst_degrees, 222.2490619337, places=8)
        self.assertAlmostEqual(ref.gmst_hours, 14.8166041289, places=8)
        self.assertAlmostEqual(ref.lmst_degrees, 129.9594619337, places=8)
        self.assertAlmostEqual(ref.lmst_hours, 8.6639641289, places=8)

    def test_timezone_equivalence(self):
        local = datetime(2026, 12, 3, 4, tzinfo=timezone(timedelta(hours=-6)))
        utc = datetime(2026, 12, 3, 10, tzinfo=timezone.utc)
        self.assertEqual(sidereal_reference(local), sidereal_reference(utc))

    def test_longitude_wrap(self):
        instant = datetime(2026, 12, 3, 10, tzinfo=timezone.utc)
        east = sidereal_reference(instant, 180.0)
        west = sidereal_reference(instant, -180.0)
        self.assertAlmostEqual(east.lmst_degrees, west.lmst_degrees, places=12)

    def test_rotation_preserves_norm_and_z(self):
        ref = sidereal_reference(
            datetime(2026, 12, 3, 10, tzinfo=timezone.utc), -92.2896
        )
        source = (2.0, -3.0, 4.0)
        rotated = rotate_about_sidereal_z(source, ref)
        self.assertAlmostEqual(sum(v*v for v in source),
                               sum(v*v for v in rotated), places=12)
        self.assertAlmostEqual(rotated[2], source[2], places=12)

    def test_local_rotation_requires_longitude(self):
        ref = sidereal_reference(datetime(2026, 12, 3, 10, tzinfo=timezone.utc))
        with self.assertRaises(ValueError):
            rotate_about_sidereal_z((1, 0, 0), ref)
        result = rotate_about_sidereal_z((1, 0, 0), ref, local=False)
        self.assertTrue(all(math.isfinite(v) for v in result))

    def test_rejects_naive_datetime_and_invalid_longitude(self):
        with self.assertRaises(ValueError):
            sidereal_reference(datetime(2026, 12, 3, 10))
        with self.assertRaises(ValueError):
            sidereal_reference(
                datetime(2026, 12, 3, 10, tzinfo=timezone.utc), 181.0
            )


    def test_pulloop_receipts_embed_epoch_and_sidereal_reference(self):
        cst = timezone(timedelta(hours=-6))
        epoch = datetime(2026, 12, 3, 4, 0, 0, tzinfo=cst)
        loop = Pulloop(
            max_steps=2,
            epoch_utc=epoch,
            sidereal_longitude_deg=-92.2896,
        )
        loop.tick(1.0)
        self.assertTrue(loop.ledger.verify())
        init_ref = loop.ledger.records[0]["payload"]["temporal_reference"]
        tick_ref = loop.ledger.records[1]["payload"]["temporal_reference"]
        self.assertEqual(init_ref["utc_iso"], "2026-12-03T10:00:00+00:00")
        self.assertEqual(init_ref["unix_timestamp"], 1796292000)
        self.assertAlmostEqual(init_ref["lmst_degrees"], 129.9594619337, places=8)
        self.assertEqual(tick_ref["unix_timestamp"], 1796292001)


if __name__ == "__main__":
    unittest.main()
