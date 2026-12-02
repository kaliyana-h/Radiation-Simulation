"""Regression guard for the selectable SPE design event (acute-exposure scenario).

The GUI exposes three canonical solar-particle events (Feb-1956 / Oct-1989 /
Aug-1972); the default is the HARD Feb-1956 because, behind a thick regolith wall,
the hard tail penetrates while the softer events are ranged out. Three things must
not silently regress:

  * the new OCT1989_SPE constant carries the fluence_cm2 that the fold's own
    normalisation implies (the phi(>30 MeV) anchor integrated over the sampled band);
  * the three events stay strictly ordered aug1972 < oct1989 < feb1956 in the deep
    (BFO) dose-equivalent behind thick shielding -- the hard event binds inside;
  * behind a thick wall the BFO quality factor FALLS with spectral hardness on the
    depth kernel (soft events reach the BFO only through slow, high-LET stopping
    protons and secondaries; the hard event's dose is carried by fast primaries);
  * the sky fraction scales the fold linearly (0.5 isotropic default, 1.0 beamed).

TARGET-BLIND: no dose value, limit, or external reference appears here. Runs without
dash or TOPAS (the acute verdict is a response-kernel fold), so it is laptop-safe.

    cd ~/topas && python3 -m unittest lunarsim.tests.test_spe_event -v
"""
import math
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import make_source as ms
from lunarsim import dosimetry
from lunarsim.bridge import WORST_CASE_SPE, OCT1989_SPE, SOFT_SPE
from lunarsim.spec import HabitatSpec, WallLayer


class _Result:
    """Minimal stand-in: assess_spe reads only result.spec (for the areal density)."""
    def __init__(self, spec):
        self.spec = spec


class TestSpeEvent(unittest.TestCase):
    def setUp(self):
        self.spec = HabitatSpec(
            name="spe_test_ref", shape="dome", inner_radius_cm=300.0,
            walls=[WallLayer(material="aluminium", thickness_cm=20.0)],
            regolith_site="mare")
        self.result = _Result(self.spec)
        self.events = [SOFT_SPE, OCT1989_SPE, WORST_CASE_SPE]  # soft -> hard

    def test_oct1989_fluence_is_band_consistent(self):
        # fluence_cm2 (display only) = the shipped K2021 fluence over 10 MeV-20 GeV.
        for sc in (OCT1989_SPE, WORST_CASE_SPE, SOFT_SPE):
            expect = (ms.k2021_integral(sc.event, 10.0)
                      - ms.k2021_integral(sc.event, 20000.0))
            self.assertAlmostEqual(sc.fluence_cm2 / expect, 1.0, places=3, msg=sc.event)

    def test_oct1989_lies_between_the_brackets(self):
        self.assertGreater(OCT1989_SPE.fluence_cm2, 0.0)
        # total band fluence ordering: hardest event has the LEAST fluence
        self.assertLess(WORST_CASE_SPE.fluence_cm2, OCT1989_SPE.fluence_cm2)
        self.assertLess(OCT1989_SPE.fluence_cm2, SOFT_SPE.fluence_cm2)
        # hardness ordering of the LEGACY King characteristic rigidity
        self.assertLess(ms.SPE_EVENTS["aug1972"][0], ms.SPE_EVENTS["oct1989"][0])
        self.assertLess(ms.SPE_EVENTS["oct1989"][0], ms.SPE_EVENTS["feb1956"][0])

    def test_folded_fluence_is_sky_times_event_fluence(self):
        for s in self.events:
            a = dosimetry.assess_spe(self.result, s, skin=False)
            self.assertAlmostEqual(a.sim_fluence_cm2 / (s.sky_fraction * s.fluence_cm2),
                                   1.0, delta=0.01, msg=s.event)

    def test_deep_dose_rises_with_hardness(self):
        bfo = [dosimetry.assess_spe(self.result, s, skin=False).bfo_msv
               for s in self.events]
        self.assertTrue(bfo[0] < bfo[1] < bfo[2],
                        f"BFO dose not monotone in hardness behind thick wall: {bfo}")

    def test_quality_factor_falls_with_hardness_behind_thick_wall(self):
        q = [dosimetry.assess_spe(self.result, s, skin=False).bfo_quality_factor
             for s in self.events]
        self.assertTrue(q[0] > q[1] > q[2],
                        f"BFO quality factor not falling with hardness: {q}")

    def test_default_sky_is_isotropic(self):
        for s in self.events:
            self.assertEqual(s.sky_fraction, dosimetry.SPE_SKY_ISOTROPIC)

    def test_beamed_sky_doubles_every_shell(self):
        import dataclasses
        for s in self.events:
            iso = dosimetry.assess_spe(self.result, s, skin=False)
            beam = dosimetry.assess_spe(
                self.result, dataclasses.replace(s, sky_fraction=dosimetry.SPE_SKY_BEAMED),
                skin=False)
            self.assertAlmostEqual(beam.bfo_msv, 2 * iso.bfo_msv, places=9)
            self.assertAlmostEqual(beam.skin_msv, 2 * iso.skin_msv, places=9)
            self.assertAlmostEqual(beam.bfo_quality_factor, iso.bfo_quality_factor,
                                   places=12)   # exp/log depth interp: last-bit only

    def test_material_indicative_flag(self):
        # 100 cm poly = 94 g/cm2, beyond the poly SPE kernel grid (75): Al fold, amber
        poly = HabitatSpec(name="p", shape="dome", inner_radius_cm=300.0,
                           walls=[WallLayer("polyethylene", 100.0)])
        reg = HabitatSpec(name="r", shape="dome", inner_radius_cm=300.0,
                          walls=[WallLayer("aluminium", 1.0),
                                 WallLayer("regolith", 50.0)])
        a = dosimetry.assess_spe(_Result(poly), WORST_CASE_SPE)
        b = dosimetry.assess_spe(_Result(reg), WORST_CASE_SPE)
        self.assertTrue(a.material_indicative)
        self.assertIn("indicative", a.validity_note)
        self.assertNotEqual(a.verdict(), "NOT ASSESSED")    # flagged, not withheld
        self.assertFalse(b.material_indicative)

    def test_hard_event_is_the_shielded_worst_case(self):
        # The default (WORST_CASE_SPE) must be the worst at the deep shell.
        bfo = {s.event: dosimetry.assess_spe(self.result, s, skin=False).bfo_msv
               for s in self.events}
        self.assertEqual(max(bfo, key=bfo.get), WORST_CASE_SPE.event)


class TestK2021Shipped(unittest.TestCase):
    """K2021 is the shipped SPE spectrum (2026-11-29); King stays reachable as legacy."""

    def test_dNdE_is_minus_derivative_of_integral(self):
        for ev in ms.SPE_EVENT_GLES:
            for e in (12.0, 30.0, 150.0, 430.0, 1500.0, 8000.0):
                h = e * 1e-5
                num = (ms.k2021_integral(ev, e - h) - ms.k2021_integral(ev, e + h)) / (2 * h)
                self.assertAlmostEqual(ms.k2021_dNdE(ev, e) / num, 1.0, places=5,
                                       msg=(ev, e))

    def test_spectrum_defaults(self):
        self.assertEqual(ms.SPE_SPECTRUM_DEFAULT, "k2021")
        e, _w = ms.spe_spectrum("feb1956")
        self.assertAlmostEqual(e[-1], 20000.0, places=6)
        e, _w = ms.spe_spectrum("feb1956", spectrum="king")
        self.assertAlmostEqual(e[-1], 3000.0, places=6)
        self.assertAlmostEqual(ms.spe_integral_fluence("feb1956", "king"),
                               ms.SPE_EVENTS["feb1956"][1])
        self.assertAlmostEqual(ms.spe_integral_fluence("feb1956")
                               / ms.k2021_integral("feb1956", 30.0), 1.0)

    def test_hard_tail_ordering(self):
        # Feb-1956 carries far less total fluence but far more above 430 MeV
        f, a = "feb1956", "aug1972"
        self.assertGreater(ms.k2021_integral(f, 430.0) / ms.k2021_integral(a, 430.0), 10)
        self.assertGreater(ms.k2021_integral(a, 10.0) / ms.k2021_integral(f, 10.0), 10)

    def test_bridge_passes_spectrum_to_make_source(self):
        from unittest import mock
        from lunarsim import bridge
        tier = bridge.RunTier("t", 1, 1, 1)
        for sc, want in ((WORST_CASE_SPE, "k2021"),
                         (bridge.SPEScenario(name="k", event="feb1956", fluence_cm2=1.0,
                                             spectrum="king"), "king")):
            with mock.patch.object(bridge.subprocess, "run") as run:
                bridge.generate_source(Path("/tmp"), tier, spe=sc)
            cmd = run.call_args[0][0]
            self.assertEqual(cmd[cmd.index("--spe-spectrum") + 1], want)

    def test_fold_reports_spectrum_and_king_is_reachable(self):
        class Spec:
            def areal_density_gcm2(self):
                return 147.5
        from lunarsim.bridge import SPEScenario
        k = dosimetry.fold_spe(SPEScenario(name="t", event="feb1956", fluence_cm2=1.0), Spec())
        o = dosimetry.fold_spe(SPEScenario(name="t", event="feb1956", fluence_cm2=1.0,
                                           spectrum="king"), Spec())
        self.assertEqual((k["spectrum"], o["spectrum"]), ("k2021", "king"))
        # the hard K2021 tail raises the deep (BFO) dose behind thick walls
        self.assertGreater(k["shells"]["deep"]["N"][0], 1.4 * o["shells"]["deep"]["N"][0])


class TestSpectrumUncertaintyDisplay(unittest.TestCase):
    """The SPE headline ± is the quoted K2021 fit accuracy (dominant), not MC."""

    def setUp(self):
        self.result = _Result(HabitatSpec(name="al", shape="dome", inner_radius_cm=250.0,
                                          walls=[WallLayer("aluminium", 20.0)]))

    def test_k2021_carries_quoted_fit_accuracy_king_does_not(self):
        import dataclasses
        for sc in (WORST_CASE_SPE, OCT1989_SPE, SOFT_SPE):
            a = dosimetry.assess_spe(self.result, sc)
            self.assertAlmostEqual(a.spectrum_uncert,
                                   ms.k2021_fit_accuracy(sc.event) / 100.0)
        self.assertAlmostEqual(dosimetry.assess_spe(self.result, WORST_CASE_SPE)
                               .spectrum_uncert, 0.21)
        king = dosimetry.assess_spe(self.result,
                                    dataclasses.replace(WORST_CASE_SPE, spectrum="king"))
        self.assertIsNone(king.spectrum_uncert)

    def test_card_shows_spectrum_fit_not_mc(self):
        try:
            from lunarsim import gui
        except ImportError:
            self.skipTest("dash not installed")
        import dataclasses
        a = dosimetry.assess_spe(self.result, WORST_CASE_SPE)
        a = dataclasses.replace(a, rel_err=0.007)
        self.assertEqual(gui._spe_pm(a), " (±~21%, spectrum fit)")
        king = dataclasses.replace(a, spectrum_uncert=None)
        self.assertEqual(gui._spe_pm(king), gui._pm(0.007))


if __name__ == "__main__":
    unittest.main()
