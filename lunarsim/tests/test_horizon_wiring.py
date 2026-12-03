"""Site-horizon wiring beyond the flood source: SPE fold factor, thin-wall kernel
analytic factor and the GUI helpers. Pure bookkeeping, target-blind."""
import math
import unittest
from dataclasses import replace

from lunarsim import dosimetry
from lunarsim.bridge import SPEScenario
from lunarsim.spec import HabitatSpec, WallLayer

F20 = 1.0 - math.sin(math.radians(20.0))


def _spec(shape="dome", t_cm=20.0):
    kw = {"burial_depth_cm": 100.0} if shape == "buried" else {}
    return HabitatSpec(name="h", shape=shape, inner_radius_cm=250.0,
                       walls=[WallLayer("aluminium", t_cm)], **kw)


def _scn(h=0.0, sky=0.5, zen=45.0):
    return SPEScenario(name="t", event="feb1956", fluence_cm2=1.0, sky_fraction=sky,
                       zenith_deg=zen, horizon_deg=h)


class SpeHorizonFactor(unittest.TestCase):
    def test_modes(self):
        f = dosimetry.spe_horizon_factor
        self.assertEqual(f(_scn(0.0), _spec()), (1.0, "open"))
        fac, mode = f(_scn(20.0), _spec())
        self.assertEqual(mode, "masked")
        self.assertAlmostEqual(fac, F20, places=12)
        for shape in ("buried", "cylinder"):
            self.assertEqual(f(_scn(20.0), _spec(shape)), (1.0, "not credited (shape)"))
        self.assertEqual(f(_scn(20.0, sky=1.0), _spec()),
                         (1.0, "beamed (Sun above horizon)"))
        # Sun at 10 deg elevation behind a 20 deg ridge: still unmasked (conservative)
        self.assertEqual(f(_scn(20.0, sky=1.0, zen=80.0), _spec()),
                         (1.0, "beamed (Sun below horizon, not masked)"))

    def test_default_scenario_is_open(self):
        self.assertEqual(SPEScenario(name="t", event="feb1956",
                                     fluence_cm2=1.0).horizon_deg, 0.0)


class FoldSpeHorizon(unittest.TestCase):
    def test_dome_scales_every_dose_by_f_open(self):
        o = dosimetry.fold_spe(_scn(0.0), _spec())
        m = dosimetry.fold_spe(_scn(20.0), _spec())
        self.assertEqual(m["sky_fraction"], 0.5)          # reported before the factor
        self.assertAlmostEqual(m["horizon_factor"], F20, places=12)
        self.assertEqual((o["horizon_factor"], o["horizon_mode"]), (1.0, "open"))
        self.assertAlmostEqual(m["folded_cm2"] / o["folded_cm2"], F20, places=9)
        for shell, qs in o["shells"].items():
            for q, (d, s) in qs.items():
                md, ms_ = m["shells"][shell][q]
                self.assertAlmostEqual(md / d, F20, places=9, msg=(shell, q))
                if s:
                    self.assertAlmostEqual(ms_ / s, F20, places=9)

    def test_non_dome_unchanged(self):
        o = dosimetry.fold_spe(_scn(0.0), _spec("cylinder"))
        m = dosimetry.fold_spe(_scn(20.0), _spec("cylinder"))
        self.assertEqual(m["horizon_mode"], "not credited (shape)")
        self.assertEqual(o["shells"], m["shells"])


class ThinwallHorizon(unittest.TestCase):
    def test_analytic_factor(self):
        spec = _spec(t_cm=2.0)
        a0 = dosimetry.assess_gcr_thinwall(spec, phi_MV=400.0)
        if a0 is None:
            self.skipTest("no thin-wall kernel")
        a1 = dosimetry.assess_gcr_thinwall(spec, phi_MV=400.0, horizon_deg=20.0)
        self.assertAlmostEqual(a1.annual_msv / a0.annual_msv, F20, places=9)
        self.assertAlmostEqual(a1.dose_rate_gy_s / a0.dose_rate_gy_s, F20, places=9)
        self.assertAlmostEqual(a1.real_flux_cm2_s / a0.real_flux_cm2_s, F20, places=9)
        self.assertAlmostEqual(a1.quality_factor, a0.quality_factor, places=12)
        self.assertAlmostEqual(a1.rel_err, a0.rel_err, places=12)
        self.assertNotIn("horizon_deg", a0.provenance)
        self.assertEqual(a1.provenance["horizon_deg"], 20.0)
        for c0, c1 in zip(a0.contributions, a1.contributions):
            self.assertAlmostEqual(c1["dose_fraction"], c0["dose_fraction"], places=12)


class GuiHelpers(unittest.TestCase):
    def setUp(self):
        try:
            from lunarsim import gui
        except ImportError as e:
            raise unittest.SkipTest(f"gui import: {e}")
        self.gui = gui

    def test_horizon_deg(self):
        g = self.gui
        self.assertEqual(g._horizon_deg(None), 0.0)
        self.assertEqual(g._horizon_deg("10"), 10.0)
        self.assertEqual(g._horizon_deg("20"), 20.0)
        self.assertEqual(g._horizon_deg("37"), 0.0)        # not a preset
        self.assertIn("0.658", g._horizon_caption("20"))

    def test_spe_scenario_carries_horizon(self):
        g = self.gui
        self.assertEqual(g._spe_scenario("feb1956").horizon_deg, 0.0)
        sc = g._spe_scenario("feb1956", None, "20")
        self.assertEqual(sc.horizon_deg, 20.0)
        self.assertEqual(sc.sky_fraction, g.SPE_SKY_DEFAULT)

    def test_thinwall_note(self):
        g = self.gui
        self.assertIsNone(g._thinwall_size_note(True, 0.0))
        col, text = g._thinwall_size_note(True, 10.0)
        self.assertEqual(col, "#d29922")
        self.assertIn("indicative", text.lower())
        self.assertIsNotNone(g._thinwall_size_note(False, 0.0))


if __name__ == "__main__":
    unittest.main()
