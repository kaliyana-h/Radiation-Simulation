"""Regression guard for the GCR headline provenance / trust flags.

Every GCR headline must say which engine produced it, carry the areal-density
confidence band, warn when the design sits within +/-20% of the kernel<->flood
crossover, and label a flat-Q fallback. These are ADVISORY strings -- the test
checks only which flags fire and their severity, never a dose (target-blind).
Dash-free and TOPAS-free, so it is laptop-safe.

    cd ~/topas && python3 -m unittest lunarsim.tests.test_headline_context -v
"""
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from lunarsim import dosimetry
from lunarsim.headline_context import (headline_flags, is_q_fallback,
                                       NEAR_GATE_FRAC, DEFAULT_CROSSOVER_GCM2,
                                       COMBINED_ENVELOPE_NOTE, systematic_band,
                                       band_text, GATE_STEP)


def _keys(flags):
    return [f["key"] for f in flags]


class TestHeadlineContext(unittest.TestCase):
    def test_crossover_matches_shipped_kernel(self):
        K = dosimetry._load_gcr_thinwall_kernel("aluminium")
        self.assertEqual(K["meta"]["crossover_gcm2"], DEFAULT_CROSSOVER_GCM2)

    def test_engine_always_first_and_named(self):
        for eng, word in (("kernel", "kernel fold"), ("flood", "flood Monte Carlo")):
            f = headline_flags(54.0, eng, 2.5)
            self.assertEqual(f[0]["key"], "engine")
            self.assertIn(word, f[0]["text"])
        with self.assertRaises(ValueError):
            headline_flags(54.0, "magic", 2.5)

    def test_confidence_band_tracks_areal_density(self):
        lv = {ad: next(f for f in headline_flags(ad, "flood", 2.5)
                       if f["key"] == "confidence")["level"]
              for ad in (5.0, 25.0, 54.0)}
        self.assertEqual(lv, {5.0: "warn", 25.0: "alert", 54.0: "ok"})

    def test_near_gate_window(self):
        g = DEFAULT_CROSSOVER_GCM2
        inside = (g * (1 - NEAR_GATE_FRAC) + 0.01, g - 0.5, g, g + 0.5,
                  g * (1 + NEAR_GATE_FRAC) - 0.01)
        outside = (g * (1 - NEAR_GATE_FRAC) - 0.5, g * (1 + NEAR_GATE_FRAC) + 0.5,
                   5.0, 54.0)
        for ad in inside:
            self.assertIn("near_gate", _keys(headline_flags(ad, "flood", 2.5)), ad)
        for ad in outside:
            self.assertNotIn("near_gate", _keys(headline_flags(ad, "flood", 2.5)), ad)

    def test_near_gate_names_the_other_engine(self):
        below = next(f for f in headline_flags(17.0, "kernel", 2.0)
                     if f["key"] == "near_gate")["text"]
        above = next(f for f in headline_flags(21.0, "flood", 2.0)
                     if f["key"] == "near_gate")["text"]
        self.assertIn("flood MC", below)
        self.assertIn("thin-wall kernel", above)

    def test_q_fallback_only_on_exact_default(self):
        d = dosimetry.DEFAULT_QUALITY_FACTOR
        self.assertTrue(is_q_fallback(d))
        self.assertFalse(is_q_fallback(d + 1e-3))
        self.assertFalse(is_q_fallback(None))
        self.assertIn("q_fallback", _keys(headline_flags(54.0, "flood", d)))
        self.assertNotIn("q_fallback", _keys(headline_flags(54.0, "flood", 2.63)))

    def test_envelope_note_says_not_one_epoch(self):
        self.assertIn("not a single solar epoch", COMBINED_ENVELOPE_NOTE)



class TestSystematicBand(unittest.TestCase):
    """The model-spread band beside the MC ±: brackets the headline, carries the
    one-sided ceiling bias, and the gate term only near the crossover. Checks
    multipliers only, never a dose (target-blind)."""

    def test_brackets_unity(self):
        for g in (0.0, 5.0, 19.0, 30.0, 54.0):
            for eng in ("kernel", "flood"):
                b = systematic_band(g, eng)
                self.assertLess(b["lo"], 1.0)
                self.assertGreater(b["hi"], 1.0)

    def test_ceiling_bias_grows_with_depth(self):
        def ceil(g):
            return next(t for t in systematic_band(g, "flood")["terms"]
                        if t["key"] == "ceiling")
        # >20 GeV/n residual only, since the 2026-11-05 tail promotion
        self.assertAlmostEqual(ceil(0.0)["hi"], 1.015, places=6)
        self.assertAlmostEqual(ceil(50.0)["hi"], 1.04, places=6)
        self.assertAlmostEqual(ceil(80.0)["hi"], 1.04, places=6)
        self.assertEqual(ceil(0.0)["lo"], 1.0)        # one-sided

    def test_bottom_node_bias_kernel_thin_only(self):
        def bn(g, eng="kernel"):
            return next((t for t in systematic_band(g, eng)["terms"]
                         if t["key"] == "bottom_node"), None)
        self.assertAlmostEqual(bn(0.0)["hi"], 1.05, places=9)
        self.assertAlmostEqual(bn(2.025)["hi"], 1.03, places=9)
        self.assertAlmostEqual(bn(6.0125)["hi"], 1.015, places=9)
        self.assertEqual(bn(0.0)["lo"], 1.0)          # one-sided: kernel reads low
        self.assertIsNone(bn(10.0))                   # 0 from 10 g/cm2 up
        self.assertIsNone(bn(30.0))
        self.assertIsNone(bn(0.0, "flood"))           # flood has the full spectrum
        b = systematic_band(0.0, "kernel")
        ceil = next(t for t in b["terms"] if t["key"] == "ceiling")["hi"]
        sym = (0.15 ** 2 + 0.25 ** 2) ** 0.5
        self.assertAlmostEqual(b["hi"], (1 + sym) * ceil * 1.05, places=9)

    def test_gate_term_only_near_crossover(self):
        far = systematic_band(54.0, "flood")
        self.assertNotIn("gate", [t["key"] for t in far["terms"]])
        at_k = systematic_band(DEFAULT_CROSSOVER_GCM2 - 1e-6, "kernel")
        at_f = systematic_band(DEFAULT_CROSSOVER_GCM2, "flood")
        gk = next(t for t in at_k["terms"] if t["key"] == "gate")
        gf = next(t for t in at_f["terms"] if t["key"] == "gate")
        self.assertAlmostEqual(gk["hi"], GATE_STEP, places=4)   # kernel reads low
        self.assertAlmostEqual(gf["lo"], 1 / GATE_STEP, places=4)  # flood reads high

    def test_orbit_gate_term_at_50(self):
        from lunarsim.headline_context import ORBIT_CROSSOVER_GCM2, ORBIT_GATE_STEP
        self.assertNotIn("gate", [t["key"] for t in
                                  systematic_band(19.0, "kernel", ORBIT_CROSSOVER_GCM2)["terms"]])
        gk = next(t for t in systematic_band(50.0 - 1e-6, "kernel", ORBIT_CROSSOVER_GCM2)["terms"]
                  if t["key"] == "gate")
        gf = next(t for t in systematic_band(50.0, "flood", ORBIT_CROSSOVER_GCM2)["terms"]
                  if t["key"] == "gate")
        # orbit kernel reads slightly HIGH of the flood: kernel band reaches down
        self.assertAlmostEqual(gk["lo"], ORBIT_GATE_STEP, places=4)
        self.assertEqual(gk["hi"], 1.0)
        self.assertAlmostEqual(gf["hi"], 1 / ORBIT_GATE_STEP, places=4)
        self.assertEqual(gf["lo"], 1.0)
        self.assertIn("orbit", gk["label"])

    def test_excluded_terms_do_not_widen(self):
        b = systematic_band(54.0, "flood")
        for key in ("q_model", "delta_ray", "physics_list"):
            self.assertFalse(next(t for t in b["terms"] if t["key"] == key)["in_band"])
        sym = (0.15 ** 2 + 0.25 ** 2 + 0.026 ** 2) ** 0.5   # CAL now symmetric
        ceil = next(t for t in b["terms"] if t["key"] == "ceiling")["hi"]
        self.assertAlmostEqual(b["hi"], (1 + sym) * ceil, places=9)
        self.assertAlmostEqual(b["lo"], 1 / (1 + sym), places=9)

    def test_cal_term_flood_only(self):
        def cal(g, eng):
            return next((t for t in systematic_band(g, eng)["terms"]
                         if t["key"] == "cal"), None)
        c = cal(54.0, "flood")
        # CAL = 1.0 since 2026-12-19: the geometric derivation's own +/-2.6%
        self.assertAlmostEqual(c["hi"], 1.026, places=12)
        self.assertAlmostEqual(c["lo"], 1 / 1.026, places=12)
        self.assertEqual(c["kind"], "sym")
        self.assertTrue(c["in_band"])
        self.assertIsNone(cal(5.0, "kernel"))          # kernel uses free-field flux

    def test_delta_ray_term(self):
        def dr(g):
            return next(t for t in systematic_band(g, "flood")["terms"]
                        if t["key"] == "delta_ray")
        self.assertAlmostEqual(dr(54.0)["hi"], 1.0034, places=9)   # measured
        self.assertAlmostEqual(dr(19.0)["hi"], 1.018, places=9)    # measured
        self.assertAlmostEqual(dr(36.5)["hi"], 1 + (0.018 + 0.0034) / 2, places=9)
        self.assertAlmostEqual(dr(5.0)["hi"], 1.018, places=9)     # held flat
        self.assertAlmostEqual(dr(150.0)["hi"], 1.0034, places=9)
        self.assertEqual(dr(30.0)["lo"], 1.0)

    def test_band_text(self):
        b = {"lo": 0.5, "hi": 2.0, "terms": []}
        self.assertEqual(band_text(100.0, b), "systematic 50–200 mSv/yr")


if __name__ == "__main__":
    unittest.main()
