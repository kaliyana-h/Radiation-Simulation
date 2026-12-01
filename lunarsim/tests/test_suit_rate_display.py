"""EVA-suit results are shown as a per-hour RATE (mSv/h), habitats stay annual.

Display-only: the suit fold itself is unchanged; these tests pin the unit
conversion and that the habitat path is untouched."""
import types
import unittest

from lunarsim.spec import HabitatSpec, WallLayer, eva_suit_spec


def _gui():
    try:
        from lunarsim import gui
    except ImportError as e:                       # dash not installed
        raise unittest.SkipTest(f"gui import: {e}")
    return gui


def _flatten(node, out):
    """Collect every string in a dash component tree."""
    if node is None:
        return out
    if isinstance(node, str):
        out.append(node)
        return out
    if isinstance(node, (list, tuple)):
        for n in node:
            _flatten(n, out)
        return out
    _flatten(getattr(node, "children", None), out)
    return out


def _job(spec):
    from lunarsim.dosimetry import assess_gcr_thinwall
    result = types.SimpleNamespace(n_batches=4, total_primaries=1000,
                                   wall_seconds=1.0, ok=True)
    job = types.SimpleNamespace(spec=spec, tier=types.SimpleNamespace(phi_mv=400.0),
                                result=result)
    a = assess_gcr_thinwall(spec, mission_days=365, phi_MV=400.0)
    return job, a


class SuitRate(unittest.TestCase):
    def setUp(self):
        self.gui = _gui()
        self.job, self.a = _job(eva_suit_spec())
        if self.a is None:
            self.skipTest("no thin-wall kernel")

    def test_per_hour_conversion(self):
        r = self.gui._per_hour_msv(self.a)
        self.assertAlmostEqual(r, self.a.equiv_rate_msv_day / 24, places=12)
        # rate × 8760 h == the annual number (same fold, only the unit differs)
        self.assertAlmostEqual(r * 24 * 365, self.a.annual_msv, places=6)

    def test_overlay_label_not_rounded_to_zero(self):
        self.assertEqual(self.gui._overlay_num(0.030552), "0.0306")
        self.assertEqual(self.gui._overlay_num(208.8), "209")

    def test_cards_headline_per_hour(self):
        cards = self.gui._thinwall_metric_cards(self.a, self.job, True)
        text = " ".join(_flatten(cards, []))
        self.assertIn("EVA SUIT DOSE RATE", text)
        self.assertIn("mSv/h", text)
        self.assertNotIn("RADIATION PROTECTION SCORE", text)
        self.assertIn("if worn 24 h a day", text)   # annual demoted to reference

    def test_analysis_and_report(self):
        body = " ".join(_flatten(self.gui._thinwall_analysis_body(
            self.a, self.job, True), []))
        self.assertIn("mSv/h", body)
        rep = self.gui._report_text(self.job, gcr=(None, self.a, None), thinwall=True)
        self.assertIn("EVA suit dose rate", rep)
        self.assertIn("mSv/h", rep)
        self.assertNotIn("Protection score", rep)


class HabitatUnchanged(unittest.TestCase):
    def test_thin_habitat_still_annual(self):
        gui = _gui()
        spec = HabitatSpec(name="thin", shape="dome", inner_radius_cm=250.0,
                           walls=[WallLayer("aluminium", 2.0)])   # 5.4 g/cm2
        self.assertTrue(gui._gcr_thinwall_applies(spec))
        job, a = _job(spec)
        if a is None:
            self.skipTest("no thin-wall kernel")
        text = " ".join(_flatten(gui._thinwall_metric_cards(a, job, True), []))
        self.assertIn("RADIATION PROTECTION SCORE", text)
        self.assertIn("mSv/yr", text)
        self.assertNotIn("mSv/h", text)


if __name__ == "__main__":
    unittest.main()
