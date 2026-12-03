#!/usr/bin/env python3
"""
[SS][TDOC-HCCGN-TEMPORAL-ROTATIONAL-REFERENCE-v1.0.0]

NEXUS / GAIA — HCCGN · SQE
UTC, Julian Date, Modified Julian Date, Unix time, GMST and optional LMST.

The GMST polynomial is the same compact approximation used by the project
input. It is suitable as a reproducible model reference, not precision
observatory-grade Earth orientation: UT1-UTC, precession/nutation model
selection and polar motion are not applied here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from typing import Sequence

UTC = timezone.utc
J2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=UTC)


@dataclass(frozen=True)
class SiderealReference:
    utc_iso: str
    unix_timestamp: int
    julian_date: float
    modified_julian_date: float
    days_since_j2000: float
    gmst_degrees: float
    gmst_hours: float
    longitude_degrees: float | None
    lmst_degrees: float | None
    lmst_hours: float | None
    model: str = "J2000_GMST_POLYNOMIAL_IAU_STYLE_APPROXIMATION"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def sidereal_reference(
    instant: datetime,
    longitude_deg: float | None = None,
) -> SiderealReference:
    """Calculate UTC/JD/MJD/Unix and Greenwich/local mean sidereal time."""
    if not isinstance(instant, datetime):
        raise TypeError("instant must be a datetime")
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("instant must be timezone-aware")
    if longitude_deg is not None:
        if not math.isfinite(longitude_deg) or not -180.0 <= longitude_deg <= 180.0:
            raise ValueError("longitude_deg must be finite and in [-180, 180]")

    utc = instant.astimezone(UTC)
    days = (utc - J2000).total_seconds() / 86400.0
    jd = 2451545.0 + days
    mjd = jd - 2400000.5
    centuries = days / 36525.0

    gmst_deg = (
        280.46061837
        + 360.98564736629 * days
        + 0.000387933 * centuries**2
        - centuries**3 / 38710000.0
    ) % 360.0
    lmst_deg = None if longitude_deg is None else (gmst_deg + longitude_deg) % 360.0

    return SiderealReference(
        utc_iso=utc.isoformat(),
        unix_timestamp=math.floor(utc.timestamp()),
        julian_date=jd,
        modified_julian_date=mjd,
        days_since_j2000=days,
        gmst_degrees=gmst_deg,
        gmst_hours=gmst_deg / 15.0,
        longitude_degrees=longitude_deg,
        lmst_degrees=lmst_deg,
        lmst_hours=None if lmst_deg is None else lmst_deg / 15.0,
    )


def rotate_about_sidereal_z(
    vector: Sequence[float],
    reference: SiderealReference,
    *,
    local: bool = True,
) -> tuple[float, float, float]:
    """
    Rotate a 3-vector about +Z by LMST (local=True) or GMST.
    This is a coordinate-frame helper, not an extra force or time integrator.
    """
    if len(vector) != 3 or not all(math.isfinite(float(v)) for v in vector):
        raise ValueError("vector must contain exactly three finite values")
    phase_deg = reference.lmst_degrees if local else reference.gmst_degrees
    if phase_deg is None:
        raise ValueError("local sidereal phase requires longitude_deg")
    angle = math.radians(phase_deg)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = map(float, vector)
    return (c * x - s * y, s * x + c * y, z)
