"""Phantom organ-depth caveat (2026-12-08, Matthiae, Berger & Reitz 2013 reweight):
advisory only -- it must not move the band or any dose, the GCR term is kernel-only,
and the SPE factor is clamped and rises toward 1 with shielding on thin walls."""
import unittest

from lunarsim import headline_context as hc


class GcrTerm(unittest.TestCase):
    def test_kernel_only_and_out_of_band(self):
        k = {t["key"]: t for t in hc.systematic_band(5.0, "kernel")["terms"]}
        f = {t["key"]: t for t in hc.systematic_band(60.0, "flood")["terms"]}
        self.assertIn("organ_depth", k)
        self.assertNotIn("organ_depth", f)
        self.assertFalse(k["organ_depth"]["in_band"])
        self.assertEqual(k["organ_depth"]["kind"], "bias")

    def test_band_edges_unchanged(self):
        for ad in (0.0, 2.0, 10.0, 18.0, 30.0):
            b = hc.systematic_band(ad, "kernel")
            used = [t for t in b["terms"] if t["in_band"]]
            sym = sum((t["hi"] - 1) ** 2 for t in used if t["kind"] == "sym") ** 0.5
            lo, hi = 1 / (1 + sym), 1 + sym
            for t in used:
                if t["kind"] == "bias":
                    lo *= t["lo"]
                    hi *= t["hi"]
            self.assertAlmostEqual(b["lo"], lo)
            self.assertAlmostEqual(b["hi"], hi)
            od = [t for t in b["terms"] if t["key"] == "organ_depth"][0]
            self.assertLessEqual(od["lo"], 1.0)
            self.assertGreaterEqual(od["hi"], 1.0)

    def test_gcr_factor_values(self):
        self.assertAlmostEqual(hc.organ_depth_factor_gcr(0.0), 1.091)
        self.assertAlmostEqual(hc.organ_depth_factor_gcr(-1.0), 1.091)
        self.assertAlmostEqual(hc.organ_depth_factor_gcr(500.0), 0.960)
        for ad in (0, 1, 3, 8, 19, 50):
            self.assertLess(abs(hc.organ_depth_factor_gcr(ad) - 1), 0.10)


class SpeFactor(unittest.TestCase):
    def test_clamped(self):
        self.assertAlmostEqual(hc.spe_organ_depth_factor(0.01, "aug1972"), 0.36)
        self.assertAlmostEqual(hc.spe_organ_depth_factor(1e4, "aug1972"), 0.85)
        self.assertAlmostEqual(hc.spe_organ_depth_factor(0.1, "aug1972", "evasuit"),
                               0.33)

    def test_rises_through_thin_walls(self):
        for mat, top in (("aluminium", 20), ("polyethylene", 10), ("evasuit", 2)):
            for ev in ("feb1956", "oct1989", "aug1972"):
                pts = [p for p in hc.ORGAN_DEPTH_SPE[mat][ev] if p[0] <= top]
                ys = [hc.spe_organ_depth_factor(x, ev, mat) for x, _ in pts]
                self.assertEqual(ys, sorted(ys), (mat, ev))

    def test_softest_event_worst(self):
        for ad in (0.5, 2.0, 5.0):
            self.assertLess(hc.spe_organ_depth_factor(ad, "aug1972"),
                            hc.spe_organ_depth_factor(ad, "feb1956"))

    def test_unknowns(self):
        self.assertIsNone(hc.spe_organ_depth_factor(None, "aug1972"))
        self.assertIsNone(hc.spe_organ_depth_factor(2.0, "nope"))
        self.assertEqual(hc.spe_organ_depth_factor(2.0, "aug1972", "unobtainium"),
                         hc.spe_organ_depth_factor(2.0, "aug1972", "aluminium"))

    def test_note_threshold(self):
        self.assertIsNotNone(hc.spe_organ_depth_note(0.5, "aug1972", "evasuit"))
        self.assertIsNone(hc.spe_organ_depth_note(20.0, "feb1956"))
        self.assertIsNone(hc.spe_organ_depth_note(None, "feb1956"))


class SpeAssessmentCarriesEvent(unittest.TestCase):
    def test_event_populated_and_dose_untouched(self):
        from lunarsim import dosimetry as d
        from lunarsim.bridge import RunResult
        from lunarsim.spec import HabitatSpec, WallLayer
        from lunarsim.gui import _spe_scenario, _spe_organ_note
        spec = HabitatSpec(name="t", shape="dome", inner_radius_cm=400.0,
                           walls=[WallLayer("aluminium", 1.0)])
        try:
            res = RunResult(spec=spec)
        except TypeError:
            res = type("R", (), {"spec": spec})()
        sc = _spe_scenario("aug1972")
        a = d.assess_spe(res, sc)
        self.assertEqual(a.event, "aug1972")
        fold = d.fold_spe(sc, spec)
        self.assertAlmostEqual(a.skin_dose_gy, fold["shells"]["skin"]["D"][0])
        self.assertIsNotNone(_spe_organ_note(a))          # 2.7 g/cm2 Al, soft event


if __name__ == "__main__":
    unittest.main()
