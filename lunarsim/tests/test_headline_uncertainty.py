"""Headline ± = MC statistics (+) the counted known uncertainties, in quadrature.

GCR: the solar-modulation phi term (Usoskin 2005: 50 MV at 90% CL -> 1 sigma
30.4 MV). Flood: the 54 g/cm2 PC sweep slope; kernel: an exact refold at phi+-sigma.
Pure arithmetic on shipped data, target-blind (no dose is compared to a reference)."""
import math
import unittest

from lunarsim import dosimetry


class PhiTerm(unittest.TestCase):
    def test_sigma(self):
        self.assertAlmostEqual(dosimetry.PHI_SIGMA_MV, 50.0 / 1.645, places=12)

    def test_flood_slope_at_400(self):
        (p0, e0), (p1, e1), _ = dosimetry.PHI_SWEEP_54
        want = abs(math.log(e1 / e0)) / (p1 - p0) * dosimetry.PHI_SIGMA_MV
        self.assertAlmostEqual(dosimetry.phi_rel_err_flood(400.0), want, places=12)
        self.assertAlmostEqual(dosimetry.phi_rel_err_flood(400.0), 0.0322, delta=5e-4)

    def test_flood_positive_across_range(self):
        for p in (300.0, 400.0, 650.0, 900.0, 1100.0, 1300.0):
            r = dosimetry.phi_rel_err_flood(p)
            self.assertGreater(r, 0.0)
            self.assertLess(r, 0.1)

    def test_kernel_is_half_spread_of_refold(self):
        from lunarsim.tests.test_pipeline import _dome_spec
        spec = _dome_spec()
        s = dosimetry.PHI_SIGMA_MV
        e = {p: dosimetry.fold_gcr_thinwall(spec, p)["E_sv_s"]
             for p in (400.0 - s, 400.0, 400.0 + s)}
        want = abs(e[400.0 - s] - e[400.0 + s]) / (2 * e[400.0])
        got = dosimetry.phi_rel_err_kernel(spec, 400.0)
        self.assertAlmostEqual(got, want, places=12)
        self.assertGreater(got, 0.0)
        self.assertLess(got, 0.1)


class Combine(unittest.TestCase):
    def test_quadrature(self):
        self.assertAlmostEqual(dosimetry.headline_rel_err(0.03, 0.04), 0.05)
        self.assertAlmostEqual(dosimetry.headline_rel_err(0.03, None, 0.04), 0.05)
        self.assertEqual(dosimetry.headline_rel_err(0.03), 0.03)

    def test_unknown_mc_stays_unknown(self):
        self.assertIsNone(dosimetry.headline_rel_err(None, 0.04))

    def test_gui_gcr_pm(self):
        try:
            from lunarsim import gui
        except ImportError:
            self.skipTest("dash not installed")
        from types import SimpleNamespace
        a = SimpleNamespace(phi_rel_err=0.04)
        self.assertEqual(gui._gcr_pm(0.03, a), " ± 5.0% (MC 3.0%, φ 4.0%)")
        self.assertEqual(gui._gcr_pm(0.03, SimpleNamespace()), gui._pm(0.03))
        self.assertEqual(gui._gcr_pm(None, a), " (error n/a)")
        self.assertEqual(gui._gcr_pm(None, a, unknown=""), "")
        # score cards: total only, no breakdown
        self.assertEqual(gui._gcr_pm(0.03, a, brief=True), " ± 5.0%")


if __name__ == "__main__":
    unittest.main()
