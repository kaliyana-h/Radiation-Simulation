"""Phantom organ-depth / size caveat, revised 2026-12-08 after the PC r20 run.

The mean-shielding reweight claimed the SPE effective dose reads up to ~3x high; the
transported 20 cm phantom refuted it (E r20/r15 0.84-1.10). Now: a measured
phantom-size spread (advisory, never applied), a GCR reweight term capped at
+-10%, and a note on the skin basis (most-exposed vs body average; see
test_skin_most_exposed.py). None of it may move the band or any dose."""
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
        self.assertIn("±10%", k["organ_depth"]["label"])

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

    def test_gcr_factor_capped(self):
        self.assertAlmostEqual(hc.organ_depth_factor_gcr(0.0), 1.091)
        self.assertAlmostEqual(hc.organ_depth_factor_gcr(-1.0), 1.091)
        self.assertAlmostEqual(hc.organ_depth_factor_gcr(500.0), 0.960)
        for ad in (0, 1, 3, 8, 19, 50, 1e4):
            self.assertLessEqual(abs(hc.organ_depth_factor_gcr(ad) - 1),
                                 hc.GCR_ORGAN_DEPTH_CAP + 1e-12)


class SpePhantomNote(unittest.TestCase):
    def test_measured_ranges(self):
        r = hc.SPE_PHANTOM_RANGE
        self.assertEqual(r["E"], (0.84, 1.10))
        self.assertEqual(r["bfo"], (0.80, 0.92))
        self.assertEqual(r["skin"], (0.87, 0.98))
        for lo, hi in r.values():
            self.assertLess(lo, hi)
            self.assertGreater(lo, 0.75)        # nothing like the refuted ~0.33

    def test_note_text(self):
        n = hc.spe_phantom_note("E")
        self.assertIn("0.84", n)
        self.assertIn("1.10", n)
        self.assertNotIn("likely high", n)
        self.assertIsNone(hc.spe_phantom_note("nope"))

    def test_old_note_retired(self):
        self.assertFalse(hasattr(hc, "spe_organ_depth_note"))

    def test_refuted_pred_still_available_for_compare(self):
        # paper/spe_depth_kernel.py compare prints it as the 'pred' column
        self.assertAlmostEqual(hc.spe_organ_depth_factor(0.01, "aug1972"), 0.36)
        self.assertIsNone(hc.spe_organ_depth_factor(None, "aug1972"))
        self.assertIsNone(hc.spe_organ_depth_factor(2.0, "nope"))


class SkinNote(unittest.TestCase):
    def test_point_ratio_retired(self):
        # Shavers' point/average ratio was a borrowed factor; the measured
        # dosimetry.SKIN_MAX_FACTOR replaces it
        self.assertFalse(hasattr(hc, "SKIN_POINT_RATIO"))
        self.assertFalse(hasattr(hc, "spe_skin_definition_note"))

    def test_fallback_note_quotes_al_factor(self):
        a = type("A", (), {"skin_max_factor": None, "kernel_wall_gcm2": 5.0,
                           "kernel_material": "polyethylene", "spectrum": "k2021",
                           "event": "oct1989"})()
        t, loud = hc.spe_skin_note(a)
        self.assertTrue(loud)
        self.assertIn("body-averaged", t)
        self.assertIn("polyethylene", t)
        self.assertIn("×2.1", t)

    def test_king_fallback(self):
        a = type("A", (), {"skin_max_factor": None, "kernel_wall_gcm2": 5.0,
                           "kernel_material": "aluminium", "spectrum": "king",
                           "event": "oct1989"})()
        t, loud = hc.spe_skin_note(a)
        self.assertTrue(loud)
        self.assertIn("King", t)


class GuiWiring(unittest.TestCase):
    def test_dose_untouched_and_notes_present(self):
        from lunarsim import dosimetry as d
        from lunarsim.bridge import RunResult
        from lunarsim.spec import HabitatSpec, WallLayer
        from lunarsim import gui
        spec = HabitatSpec(name="t", shape="dome", inner_radius_cm=400.0,
                           walls=[WallLayer("aluminium", 1.0)])
        try:
            res = RunResult(spec=spec)
        except TypeError:
            res = type("R", (), {"spec": spec})()
        sc = gui._spe_scenario("aug1972")
        a = d.assess_spe(res, sc)
        self.assertEqual(a.event, "aug1972")
        fold = d.fold_spe(sc, spec)
        self.assertAlmostEqual(a.skin_dose_gy, fold["shells"]["skin"]["D"][0])
        self.assertFalse(hasattr(gui, "_spe_organ_note"))
        text, loud = gui._spe_skin_note(a)        # 2.7 g/cm2 Al: measured factor
        self.assertFalse(loud)
        self.assertIn("most-exposed", text)
        card = str(gui._spe_score_card(a))
        self.assertNotIn("likely high", card)
        self.assertIn("most-exposed area", card)
        self.assertIn("body average", card)


if __name__ == "__main__":
    unittest.main()
