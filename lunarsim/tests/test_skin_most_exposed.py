"""Most-exposed skin (2026-12-09): body-averaged skin x the transported basal-layer
cap factor (dosimetry.SKIN_MAX_FACTOR, paper/spe_skin_cap.py, PC run aa47d2b;
thin walls and suit re-measured by the bin-fold probe 7240229). The
1500 mGy-Eq skin limit is judged on it; the body average stays the skin_mgy_eq
value and is shown alongside."""
import dataclasses
import math
import unittest

from lunarsim import dosimetry as d
from lunarsim import gui
from lunarsim.bridge import RunResult
from lunarsim.spec import HabitatSpec, WallLayer, eva_suit_spec


def _assess(event, walls, shape="dome", horizon=0.0):
    spec = (eva_suit_spec() if shape == "eva" else
            HabitatSpec(name="t", shape=shape, inner_radius_cm=400.0, walls=walls))
    try:
        res = RunResult(spec=spec)
    except TypeError:
        res = type("R", (), {"spec": spec})()
    sc = gui._spe_scenario(event)
    if horizon:
        sc = dataclasses.replace(sc, horizon_deg=horizon)
    return d.assess_spe(res, sc)


class Factor(unittest.TestCase):
    def test_measured_points(self):
        f = d.skin_max_factor(5.0, "oct1989")
        self.assertAlmostEqual(f["factor"], 2.41)
        self.assertAlmostEqual(f["rel_err"], 0.18 / 2.41)
        self.assertIsNone(f["held"])

    def test_interpolation(self):
        f = d.skin_max_factor(3.5, "oct1989")["factor"]
        self.assertAlmostEqual(f, 0.5 * (2.43 + 2.41))
        f = d.skin_max_factor(15.0, "feb1956")["factor"]
        self.assertAlmostEqual(f, 0.5 * (1.78 + 1.67))

    def test_held_flags(self):
        self.assertEqual(d.skin_max_factor(54.0, "aug1972")["held"], "above")
        self.assertAlmostEqual(d.skin_max_factor(54.0, "aug1972")["factor"], 2.39)
        self.assertIsNone(d.skin_max_factor(20.0, "aug1972")["held"])
        self.assertAlmostEqual(d.skin_max_factor(-1.0, "feb1956")["factor"], 3.25)
        s = d.skin_max_factor(0.28, "aug1972", "evasuit")
        self.assertEqual(s["held"], "single")
        self.assertAlmostEqual(s["factor"], 5.25)          # bin fold (was node 8.17)

    def test_not_measured(self):
        self.assertIsNone(d.skin_max_factor(5.0, "oct1989", "polyethylene"))
        self.assertIsNone(d.skin_max_factor(5.0, "oct1989", spectrum="king"))
        self.assertIsNone(d.skin_max_factor(5.0, "nope"))
        self.assertIsNone(d.skin_max_factor(None, "oct1989"))

    def test_factors_exceed_one_and_fall_with_depth_on_al(self):
        # the factor peaks near 0.25 g/cm2 (bin fold) and falls from there on
        for ev, pts in d.SKIN_MAX_FACTOR["aluminium"].items():
            fs = [p[1] for p in pts]
            self.assertTrue(all(f > 1.0 for f in fs), ev)
            tail = [p[1] for p in pts if p[0] >= 0.25]
            self.assertEqual(tail, sorted(tail, reverse=True), ev)

    def test_bin_fold_points(self):
        for ev, (f25, f05, f1) in {"feb1956": (4.27, 3.21, 2.69),
                                   "oct1989": (3.54, 2.96, 2.72),
                                   "aug1972": (6.25, 4.45, 3.58)}.items():
            for x, f in ((0.25, f25), (0.5, f05), (1.0, f1)):
                r = d.skin_max_factor(x, ev)
                self.assertAlmostEqual(r["factor"], f)
                self.assertFalse(r["node_fold"], (ev, x))
        self.assertAlmostEqual(d.skin_max_factor(0.75, "aug1972")["factor"],
                               0.5 * (4.45 + 3.58))
        for ev, f in (("feb1956", 3.75), ("oct1989", 3.26), ("aug1972", 5.25)):
            s = d.skin_max_factor(0.25, ev, "evasuit")
            self.assertAlmostEqual(s["factor"], f)
            self.assertFalse(s["node_fold"])

    def test_node_fold_flag(self):
        self.assertTrue(d.skin_max_factor(0.0, "oct1989")["node_fold"])
        self.assertTrue(d.skin_max_factor(0.1, "oct1989")["node_fold"])   # 0 <-> .25
        self.assertFalse(d.skin_max_factor(0.6, "oct1989")["node_fold"])  # .5 <-> 1
        self.assertTrue(d.skin_max_factor(1.5, "oct1989")["node_fold"])   # 1 <-> 2
        self.assertTrue(d.skin_max_factor(5.0, "oct1989")["node_fold"])
        self.assertTrue(d.skin_max_factor(54.0, "oct1989")["node_fold"])
        for w, *_ in d.SKIN_MAX_FACTOR["aluminium"]["oct1989"]:
            self.assertEqual(("aluminium", w) in d.SKIN_MAX_NODE_FOLD,
                             w in (0.0, 2.0, 5.0, 10.0, 20.0))


class Assessment(unittest.TestCase):
    def test_al_dome(self):
        a = _assess("oct1989", [WallLayer("aluminium", 1.0)])
        f = d.skin_max_factor(a.kernel_wall_gcm2, "oct1989")["factor"]
        self.assertAlmostEqual(a.skin_max_factor, f)
        self.assertAlmostEqual(a.skin_max_mgy_eq, a.skin_mgy_eq * f)
        self.assertAlmostEqual(a.skin_limit_mgy_eq, a.skin_max_mgy_eq)
        self.assertAlmostEqual(a.skin_fraction_of_limit(), a.skin_max_mgy_eq / 1500.0)
        self.assertAlmostEqual(a.skin_avg_fraction_of_limit(), a.skin_mgy_eq / 1500.0)
        self.assertAlmostEqual(a.skin_max_rel_err,
                               math.hypot(a.skin_rel_err or 0.0,
                                          a.skin_max_factor_rel_err))
        self.assertFalse(a.skin_max_lower_bound)     # soft share small behind 2.7

    def test_horizon_makes_lower_bound(self):
        a = _assess("oct1989", [WallLayer("aluminium", 1.0)], horizon=20.0)
        self.assertTrue(a.skin_max_lower_bound)
        self.assertTrue(any("horizon" in r for r in a.skin_max_lower_bound_reasons))

    def test_eva_suit_lower_bound(self):
        a = _assess("feb1956", [], shape="eva")
        self.assertEqual(a.skin_max_held, "single")
        self.assertTrue(a.skin_max_lower_bound)
        self.assertIn("≥", str(gui._spe_score_card(a)))

    def test_node_fold_note(self):
        from lunarsim import headline_context as hc
        a = _assess("oct1989", [WallLayer("aluminium", 1.0)])      # 2.7 g/cm2
        self.assertTrue(a.skin_max_node_fold)
        txt, _loud = hc.spe_skin_note(a)
        self.assertIn("node fold", txt)
        s = _assess("feb1956", [], shape="eva")
        self.assertFalse(s.skin_max_node_fold)
        self.assertNotIn("node fold", hc.spe_skin_note(s)[0])

    def test_poly_falls_back_to_body_average(self):
        a = _assess("oct1989", [WallLayer("polyethylene", 10.0)])
        self.assertIsNone(a.skin_max_mgy_eq)
        self.assertAlmostEqual(a.skin_limit_mgy_eq, a.skin_mgy_eq)
        card = str(gui._spe_score_card(a))
        self.assertIn("body average", card)
        self.assertIn("skin, body average", card)
        self.assertIn("not measured", card)


class Gui(unittest.TestCase):
    def setUp(self):
        self.a = _assess("aug1972", [WallLayer("aluminium", 1.0)])

    def test_card(self):
        card = str(gui._spe_score_card(self.a))
        self.assertIn("most-exposed area", card)
        self.assertIn("body average", card)
        self.assertIn("1500 mGy-Eq", card)
        self.assertIn("⚠", card)                       # Aug-72 behind 1 cm: > limit

    def test_pm_prefix(self):
        pm = gui._spe_pm(self.a, "skin_max")
        self.assertIn("±", pm)
        self.assertNotEqual(pm, gui._spe_pm(self.a, "skin_rbe"))

    def test_analysis_rows(self):
        body = str(gui._spe_analysis_body(self.a, None))
        self.assertIn("most-exposed area", body)
        self.assertIn("body average", body)


if __name__ == "__main__":
    unittest.main()
