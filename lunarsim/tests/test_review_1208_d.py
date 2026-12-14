"""Review 2026-12-08 follow-ups: skin judged in mGy-Eq (RBE 1.5 x D) vs the
1500 mGy-Eq 30-day limit; #7 NASA career verdict on a NASA-Q basis (scored twin, or
ICRP x 1.20 organ-level estimate) while ESA/Roscosmos stay on ICRP Q; #3 GATE_STEP
reported as engine x quantity switch with no number moving."""
import unittest

from lunarsim import dosimetry as d
from lunarsim import gui
from lunarsim import headline_context as hc


def _a(q=2.0, rate=1.0e-9):
    return d.DoseAssessment(real_flux_cm2_s=4.0, sim_fluence_cm2=1.0,
                            dose_rate_gy_s=rate, quality_factor=q, mission_days=180.0)


class CareerBasis(unittest.TestCase):
    def test_estimate_is_icrp_times_ratio(self):
        a = _a()
        ca, lbl = d.career_basis(a)
        self.assertAlmostEqual(d.NASA_Q_ORGAN_RATIO, 1.20)
        self.assertAlmostEqual(ca.annual_msv, a.annual_msv * 1.20)
        self.assertAlmostEqual(ca.dose_rate_gy_s, a.dose_rate_gy_s)
        self.assertIn("est.", lbl)
        self.assertAlmostEqual(a.quality_factor, 2.0)       # input untouched

    def test_scored_twin_wins(self):
        a, n = _a(), _a(q=3.1)
        ca, lbl = d.career_basis(a, n)
        self.assertIs(ca, n)
        self.assertIn("scored", lbl)
        self.assertEqual(d.career_basis(None), (None, None))

    def test_standards_basis(self):
        b = {k: basis for k, _n, _note, basis in gui.SCORE_STANDARDS}
        self.assertEqual(b, {"career": "nasa", "esa_career": "icrp"})
        self.assertEqual(hc.NASA_Q_RATIO, d.NASA_Q_ORGAN_RATIO)

    def test_score_card_rows(self):
        a = _a()
        ca = d.career_basis(a)[0]
        card = str(gui._score_card(a.annual_msv, "", a, career_assess=ca))
        self.assertIn(f"{ca.fraction_of('career') * 100:.0f}", card)
        self.assertIn(f"{a.fraction_of('esa_career') * 100:.0f}", card)
        self.assertIn("NASA-Q", card)
        kv = str(gui._career_kv(a))
        self.assertIn(f"{ca.annual_msv:.1f} mSv/yr", kv)
        self.assertIn("n/a", str(gui._career_kv(None)))


class SkinUnit(unittest.TestCase):
    def setUp(self):
        from lunarsim.bridge import RunResult
        from lunarsim.spec import HabitatSpec, WallLayer
        spec = HabitatSpec(name="t", shape="dome", inner_radius_cm=400.0,
                           walls=[WallLayer("aluminium", 1.0)])
        try:
            res = RunResult(spec=spec)
        except TypeError:
            res = type("R", (), {"spec": spec})()
        self.a = d.assess_spe(res, gui._spe_scenario("aug1972"))

    def test_mgy_eq_and_fraction(self):
        a = self.a
        self.assertAlmostEqual(a.skin_mgy_eq, 1.5 * a.skin_dose_gy * 1e3)
        self.assertAlmostEqual(a.skin_avg_fraction_of_limit(), a.skin_mgy_eq / 1500.0)
        # the limit is judged on the most-exposed skin (Al dome: factor measured)
        self.assertAlmostEqual(a.skin_fraction_of_limit(), a.skin_max_mgy_eq / 1500.0)
        self.assertEqual(d.DOSE_LIMITS_MSV["nasa_30day_skin"], 1500.0)
        self.assertEqual(a.skin_rbe_rel_err, a.skin_rel_err)

    def test_card_and_pm(self):
        card = str(gui._spe_score_card(self.a))
        self.assertIn("mGy-Eq", card)
        self.assertIn("1500 mGy-Eq", card)
        self.assertEqual(gui._spe_pm(self.a, "skin_rbe"),
                         gui._spe_pm(self.a, "skin_rbe"))     # resolves, no error
        self.assertTrue(gui._spe_pm(self.a, "skin_rbe").strip().startswith(("±", "≥")))


class GateSplit(unittest.TestCase):
    def test_product_and_label(self):
        self.assertAlmostEqual(hc.GATE_STEP_ENGINE * hc.GATE_STEP_QUANTITY, hc.GATE_STEP)
        self.assertAlmostEqual(hc.GATE_STEP_QUANTITY, 1.0)   # split retired 2026-12-14 (floor)
        self.assertLess(hc.GATE_STEP, 1.10)
        self.assertTrue(any(t["key"] == "gate"
                            for t in hc.systematic_band(18.0, "kernel")["terms"]))
        for ad in (5.0, 18.0, 25.0, 60.0):
            for eng in ("kernel", "flood"):
                for t in hc.systematic_band(ad, eng)["terms"]:
                    if t["key"] == "gate":
                        self.assertIn("lining H → organ E", t["label"])


if __name__ == "__main__":
    unittest.main()
