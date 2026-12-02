"""GCR horizon mask (make_source --horizon / RunTier.horizon_deg).

Pure geometry and bookkeeping, target-blind: the open-sky fraction is
1 - sin(alpha), the rings stay above the horizon, the total histories are kept,
alpha = 0 is the unchanged source, and the flood normalisation multiplies by
f_open exactly once."""
import math
import re
import unittest
from dataclasses import replace
from types import SimpleNamespace

from lunarsim import dosimetry
from lunarsim.bridge import FULL_RUN


def _ms():
    return dosimetry._load_make_source()


def _block(ms, horizon, rings=6, azimuth=12, histories=140):
    return ms.gcr_block(rings, azimuth, 400.0, histories, ring_weights="solidangle",
                        horizon_deg=horizon)


class OpenSkyFraction(unittest.TestCase):
    def test_values(self):
        ms = _ms()
        for a in (0.0, 5.0, 10.0, 20.0, 45.0):
            want = 1.0 - math.sin(math.radians(a))
            self.assertAlmostEqual(ms.open_sky_fraction(a), want, places=12)
            self.assertAlmostEqual(dosimetry.sky_open_fraction(a), want, places=12)

    def test_range(self):
        ms = _ms()
        for bad in (-1.0, 90.0, 120.0):
            with self.assertRaises(ValueError):
                ms.open_sky_fraction(bad)
            with self.assertRaises(ValueError):
                dosimetry.sky_open_fraction(bad)

    def test_solid_angle_by_quadrature(self):
        # Omega_open / 2pi = integral of sin(theta) over zenith 0..90-alpha
        for a in (10.0, 20.0):
            tmax = math.radians(90.0 - a)
            n = 20000
            q = sum(math.sin((k + 0.5) * tmax / n) for k in range(n)) * tmax / n
            self.assertAlmostEqual(q, dosimetry.sky_open_fraction(a), places=7)


class RingBands(unittest.TestCase):
    def test_shares_sum_to_one(self):
        ms = _ms()
        for a in (0.0, 10.0, 20.0):
            self.assertAlmostEqual(sum(ms.ring_band_shares(6, a)), 1.0, places=12)

    def test_unnormalised_shares_are_the_open_fraction(self):
        # the raw cap bands of the full hemisphere sum to 1 - sin(alpha)
        a = 20.0
        c = math.cos(math.radians(a)) ** 2
        raw = sum(math.sqrt(1 - r * c / 6) - math.sqrt(1 - (r + 1) * c / 6)
                  for r in range(6))
        self.assertAlmostEqual(raw, 1.0 - math.sin(math.radians(a)), places=12)

    def test_zero_horizon_is_legacy_arithmetic(self):
        ms = _ms()
        legacy = [math.sqrt(1.0 - r / 6) - math.sqrt(1.0 - (r + 1) / 6) for r in range(6)]
        self.assertEqual(ms.ring_band_shares(6), legacy)
        self.assertEqual(ms.ring_band_shares(6, 0.0), legacy)

    def test_equal_scheme_refuses_a_mask(self):
        with self.assertRaises(ValueError):
            _ms().ring_histories(6, 12, 140, "equal", 10.0)


class SourceBlock(unittest.TestCase):
    def test_zero_horizon_byte_identical(self):
        ms = _ms()
        self.assertEqual(_block(ms, 0.0),
                         ms.gcr_block(6, 12, 400.0, 140, ring_weights="solidangle"))
        self.assertNotIn("HORIZON", _block(ms, 0.0))

    def test_total_histories_preserved(self):
        ms = _ms()
        for a in (0.0, 10.0, 20.0):
            n = [int(v) for v in re.findall(r"NumberOfHistoriesInRun\s*=\s*(\d+)",
                                             _block(ms, a))]
            self.assertEqual(sum(n), 6 * 12 * 140, a)

    def test_rings_stay_above_horizon(self):
        ms = _ms()
        for a in (10.0, 20.0, 45.0):
            text = _block(ms, a)
            self.assertIn("HORIZON MASK: elevation", text)
            zen = [float(v) for v in re.findall(r"GAim\d+/RotY\s*=\s*([\d.]+) deg", text)]
            self.assertTrue(zen)
            self.assertLess(max(zen), 90.0 - a)

    def test_histories_follow_open_solid_angle(self):
        # each ring's histories track its solid-angle share of the open cap
        ms = _ms()
        a, R, A, H = 20.0, 6, 12, 140
        hist = ms.ring_histories(R, A, H, "solidangle", a)
        shares = ms.ring_band_shares(R, a)
        for r in range(R):
            self.assertAlmostEqual(sum(hist[r]) / (R * A * H), shares[r], delta=1e-3)


class Normalisation(unittest.TestCase):
    def test_sky_open_from_tier(self):
        self.assertEqual(dosimetry._sky_open(SimpleNamespace(tier=FULL_RUN)), 1.0)
        self.assertEqual(dosimetry._sky_open(SimpleNamespace()), 1.0)
        t = replace(FULL_RUN, horizon_deg=20.0)
        self.assertAlmostEqual(dosimetry._sky_open(SimpleNamespace(tier=t)),
                               1.0 - math.sin(math.radians(20.0)), places=12)

    def test_species_tier_keeps_horizon(self):
        from lunarsim.jobs import _species_tier
        t = replace(FULL_RUN, horizon_deg=10.0)
        self.assertEqual(_species_tier(t, 56).horizon_deg, 10.0)

    def test_horizon_stamp(self):
        self.assertEqual(dosimetry.horizon_stamp(FULL_RUN), {})
        self.assertEqual(dosimetry.horizon_stamp(None), {})
        self.assertEqual(dosimetry.horizon_stamp(replace(FULL_RUN, horizon_deg=10.0)),
                         {"horizon_deg": 10.0})

    def test_assess_composition_scales_by_f_open(self):
        from lunarsim.tests.test_pipeline import _FakeSpeciesRun, _dome_spec
        sp = next(iter(dosimetry.active_composition()))

        def fake(tier):
            r = _FakeSpeciesRun(_dome_spec(), doseeq=3.0e-13, frac=0.1)
            r.tier = tier
            return r
        open_ = dosimetry.assess_composition([(sp, fake(FULL_RUN))], phi_MV=400.0)
        masked = dosimetry.assess_composition(
            [(sp, fake(replace(FULL_RUN, horizon_deg=20.0)))], phi_MV=400.0)
        f = 1.0 - math.sin(math.radians(20.0))
        self.assertAlmostEqual(masked.dose_rate_gy_s / open_.dose_rate_gy_s, f, places=9)
        self.assertNotIn("horizon_deg", open_.provenance)
        self.assertEqual(masked.provenance["horizon_deg"], 20.0)

    def test_assess_scales_by_f_open(self):
        from lunarsim.tests.test_pipeline import _FakeSpeciesRun, _dome_spec
        r0 = _FakeSpeciesRun(_dome_spec(), doseeq=None, frac=None)
        r0.tier = FULL_RUN
        r1 = _FakeSpeciesRun(_dome_spec(), doseeq=None, frac=None)
        r1.tier = replace(FULL_RUN, horizon_deg=10.0)
        a0, a1 = dosimetry.assess(r0), dosimetry.assess(r1)
        self.assertAlmostEqual(a1.dose_rate_gy_s / a0.dose_rate_gy_s,
                               1.0 - math.sin(math.radians(10.0)), places=9)


if __name__ == "__main__":
    unittest.main()
