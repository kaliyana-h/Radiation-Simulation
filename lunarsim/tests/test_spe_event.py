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
        bfo = [dosimetry.assess_spe(self.result, s, skin=False).bfo_mgy_eq
               for s in self.events]
        self.assertTrue(bfo[0] < bfo[1] < bfo[2],
                        f"BFO dose not monotone in hardness behind thick wall: {bfo}")

    def test_quality_factor_falls_with_hardness_behind_thick_wall(self):
        def q_bfo(s):     # NASA-Q mean quality factor of the BFO (3-6 cm) shell
            sh = dosimetry.fold_spe(s, self.result.spec)["shells"][dosimetry.SPE_BFO_SHELL]
            return sh["N"][0] / sh["D"][0]
        q = [q_bfo(s) for s in self.events]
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
            self.assertAlmostEqual(beam.bfo_mgy_eq, 2 * iso.bfo_mgy_eq, places=9)
            self.assertAlmostEqual(beam.effective_msv, 2 * iso.effective_msv, places=9)
            self.assertAlmostEqual(beam.skin_msv, 2 * iso.skin_msv, places=9)
            self.assertEqual(beam.quality_factor, dosimetry.SPE_BFO_RBE)   # RBE fixed

    def test_material_indicative_flag(self):
        # mixed column, poly 47 + Al 27 g/cm2 (64% / 36%): neither reaches 80%, so no
        # material kernel fits -> Al fold, amber. (Pure poly to 200 g/cm2 has its own.)
        poly = HabitatSpec(name="p", shape="dome", inner_radius_cm=300.0,
                           walls=[WallLayer("polyethylene", 50.0),
                                  WallLayer("aluminium", 10.0)])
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
        bfo = {s.event: dosimetry.assess_spe(self.result, s, skin=False).bfo_mgy_eq
               for s in self.events}
        self.assertEqual(max(bfo, key=bfo.get), WORST_CASE_SPE.event)


class TestBfoQuantity(unittest.TestCase):
    """Review 2026-12-08 #1: BFO = RBE 1.5 x absorbed dose of the 3-6 cm shell, in
    mGy-Eq (NASA-STD-3001 250 mGy-Eq 30-day limit); effective dose alongside."""

    def test_bfo_is_rbe_times_mid_shell_absorbed(self):
        spec = HabitatSpec(name="al", shape="dome", inner_radius_cm=250.0,
                           walls=[WallLayer("aluminium", 1.0)])
        a = dosimetry.assess_spe(_Result(spec), WORST_CASE_SPE, skin=False)
        mid = dosimetry.fold_spe(WORST_CASE_SPE, spec)["shells"]["mid"]["D"][0]
        self.assertEqual(a.headline, "bfo")
        self.assertEqual(a.unit, "mGy-Eq")
        self.assertAlmostEqual(a.bfo_mgy_eq, 1.5 * mid * 1e3, places=9)
        self.assertAlmostEqual(a.event_msv, a.bfo_mgy_eq, places=9)   # headline = BFO
        self.assertEqual(dosimetry.assess_spe(_Result(spec), WORST_CASE_SPE).unit, "mSv")

    def test_thin_wall_bfo_no_longer_understated(self):
        # behind 1 cm Al the soft Aug-1972 event: 3-6 cm RBE dose well above the old
        # 6-11 cm NASA-H (the understatement the review found)
        spec = HabitatSpec(name="al", shape="dome", inner_radius_cm=250.0,
                           walls=[WallLayer("aluminium", 1.0)])
        a = dosimetry.assess_spe(_Result(spec), SOFT_SPE, skin=False)
        self.assertGreater(a.bfo_mgy_eq, 1.5 * a.deep_msv)

    def test_effective_is_organ_weighted(self):
        spec = HabitatSpec(name="al", shape="dome", inner_radius_cm=250.0,
                           walls=[WallLayer("aluminium", 20.0)])
        a = dosimetry.assess_spe(_Result(spec), WORST_CASE_SPE, skin=False)
        f = dosimetry.fold_spe(WORST_CASE_SPE, spec)
        org = dosimetry._load_spe_depth_kernel("aluminium")["meta"]["organs"]
        e = sum(w * f["shells"][sh]["N"][0] for sh, w in org) * 1e3
        self.assertAlmostEqual(a.effective_msv, e, places=9)
        self.assertAlmostEqual(sum(w for _s, w in org), 1.0, places=9)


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

    def test_k2021_spectrum_uncert_is_dose_weighted_linear(self):
        import dataclasses
        for sc in (WORST_CASE_SPE, OCT1989_SPE, SOFT_SPE):
            a = dosimetry.assess_spe(self.result, sc)
            ds = [ms.K2021_GLE[g][6] / 100.0 for g in ms.SPE_EVENT_GLES[sc.event]]
            for u in (a.spectrum_uncert, a.bfo_spectrum_uncert, a.skin_spectrum_uncert):
                # a dose-weighted mean of the GLE Deltas: inside [min, max]
                self.assertGreaterEqual(u, min(ds) - 1e-12)
                self.assertLessEqual(u, max(ds) + 1e-12)
            self.assertEqual(a.spectrum_uncert, a.skin_spectrum_uncert)  # skin=True
            for f in (a.below_fit_fraction, a.bfo_below_fit_fraction):
                self.assertGreaterEqual(f, 0.0)
                self.assertLessEqual(f, 1.0)
        # one GLE: its Delta exactly, at every shell
        a = dosimetry.assess_spe(self.result, WORST_CASE_SPE)
        self.assertAlmostEqual(a.spectrum_uncert, 0.21)
        self.assertAlmostEqual(a.bfo_spectrum_uncert, 0.21)
        # the headline follows the skin flag
        b = dosimetry.assess_spe(self.result, OCT1989_SPE, skin=False)
        self.assertEqual(b.spectrum_uncert, b.bfo_spectrum_uncert)
        king = dosimetry.assess_spe(self.result,
                                    dataclasses.replace(WORST_CASE_SPE, spectrum="king"))
        self.assertIsNone(king.spectrum_uncert)
        self.assertIsNone(king.below_fit_fraction)
        self.assertFalse(king.spectrum_extrapolated)
        self.assertEqual(king.total_rel_err, king.rel_err)

    def test_per_gle_weights_sum_to_event(self):
        nodes = (10.0, 30.0, 100.0, 1000.0, 20000.0)
        for ev in ("oct1989", "aug1972"):
            tot = dosimetry._spe_loglog_weights(ev, None, None, nodes, model="k2021")
            per = [dosimetry._spe_loglog_weights(ev, None, None, nodes, model="k2021",
                                                 gle=g) for g in ms.SPE_EVENT_GLES[ev]]
            for j, pts in enumerate(tot):
                for k, (t, w) in enumerate(pts):
                    self.assertAlmostEqual(sum(p[j][k][1] for p in per), w,
                                           delta=1e-9 * abs(w) + 1e-30)
        with self.assertRaises(ValueError):
            dosimetry._spe_loglog_weights("feb1956", None, None, nodes, model="king",
                                          gle=5)

    def test_weights_below_split(self):
        nodes = (10.0, 30.0, 100.0)
        w = dosimetry._spe_loglog_weights("feb1956", None, None, nodes, model="k2021")
        lo = dosimetry._spe_weights_below(w, nodes, 30.0)
        self.assertTrue(all(x == wt for (_, x), (_, wt) in zip(lo[0], w[0])))
        self.assertTrue(all(x == 0.0 for _, x in lo[1]))

    def test_total_rel_err_is_quadrature(self):
        import dataclasses
        a = dosimetry.assess_spe(self.result, WORST_CASE_SPE)
        a = dataclasses.replace(a, rel_err=0.03, skin_rel_err=0.04)
        self.assertAlmostEqual(a.total_rel_err, (0.21 ** 2 + 0.03 ** 2) ** 0.5)
        self.assertAlmostEqual(a.skin_total_rel_err, (0.21 ** 2 + 0.04 ** 2) ** 0.5)

    def test_extrapolated_flag(self):
        import dataclasses
        a = dosimetry.assess_spe(self.result, WORST_CASE_SPE)
        self.assertFalse(dataclasses.replace(a, below_fit_fraction=0.09)
                         .spectrum_extrapolated)
        self.assertTrue(dataclasses.replace(a, below_fit_fraction=0.10)
                        .spectrum_extrapolated)

    def test_card_shows_total_with_breakdown(self):
        try:
            from lunarsim import gui
        except ImportError:
            self.skipTest("dash not installed")
        import dataclasses
        a = dosimetry.assess_spe(self.result, WORST_CASE_SPE)
        a = dataclasses.replace(a, rel_err=0.007, skin_rel_err=0.012,
                                below_fit_fraction=0.0, skin_below_fit_fraction=0.0)
        self.assertEqual(gui._spe_pm(a), " ± 21% (spectrum 21%, MC 0.7%)")
        self.assertEqual(gui._spe_pm(a, "skin"), " ± 21% (spectrum 21%, MC 1.2%)")
        ex = dataclasses.replace(a, below_fit_fraction=0.25)
        self.assertTrue(gui._spe_pm(ex).startswith(" ≥ ±21% (spectrum 21%, MC 0.7%; 25%"))
        king = dataclasses.replace(a, spectrum_uncert=None)
        self.assertEqual(gui._spe_pm(king), gui._pm(0.007))
        # score cards: total only; the floor mark survives
        self.assertEqual(gui._spe_pm(a, brief=True), " ± 21%")
        self.assertEqual(gui._spe_pm(ex, brief=True), " ≥ ±21%")

    def test_selector_change_refolds_without_rerun(self):
        try:
            from lunarsim import gui
        except ImportError:
            self.skipTest("dash not installed")
        import dataclasses
        from lunarsim.jobs import Job
        SPE_SCENARIOS = gui.SPE_SCENARIOS
        spe = dataclasses.replace(WORST_CASE_SPE, horizon_deg=20.0)
        job = Job(id="j", spec=self.result.spec, tier=None, target_rel_err=0.05,
                  max_batches=1, spe=spe, combined=True)
        ev = next(k for k, v in SPE_SCENARIOS.items() if v.event != spe.event)
        view = gui._job_with_selected_spe(job, ev, "1.0")
        self.assertEqual(view.spe.event, SPE_SCENARIOS[ev].event)
        self.assertEqual(view.spe.sky_fraction, 1.0)
        self.assertEqual(view.spe.horizon_deg, 20.0)   # horizon kept from the run
        self.assertIs(job.spe, spe)                     # the stored job is untouched
        self.assertIsNot(view, job)
        # GCR-only jobs and unset selectors pass through
        self.assertIs(gui._job_with_selected_spe(dataclasses.replace(job, spe=None),
                                                 ev, "1.0").spe, None)
        self.assertIs(gui._job_with_selected_spe(job, None, None), job)
        # the refolded dose follows the new event
        a0 = dosimetry.assess_spe(self.result, job.spe)
        a1 = dosimetry.assess_spe(self.result, view.spe)
        self.assertNotAlmostEqual(a0.event_msv, a1.event_msv, places=3)

if __name__ == "__main__":
    unittest.main()
