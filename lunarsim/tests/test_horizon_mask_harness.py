"""paper/horizon_mask_ab.py ray-trace predictions (pure geometry, target-blind)."""
import math
import sys
import unittest
from pathlib import Path

_PAPER = Path(__file__).resolve().parents[2] / "paper"
if str(_PAPER) not in sys.path:
    sys.path.insert(0, str(_PAPER))


class HorizonHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import horizon_mask_ab as h
        cls.h = h
        cls.ds = h.wsf.designs()

    def test_dome_slant_equals_areal_at_zenith(self):
        for n in ("al19", "al54"):
            sp = self.ds[n]
            self.assertAlmostEqual(self.h.slant_gcm2(sp, 0.0), sp.areal_density_gcm2(),
                                   delta=0.02 * sp.areal_density_gcm2())

    def test_dome_prediction_is_one_minus_sin(self):
        for a in (10.0, 20.0):
            lo, hi, _ = self.h.prediction_band(self.ds["al54"], a)
            f = 1.0 - math.sin(math.radians(a))
            self.assertLess(abs(lo - f), 0.01)
            self.assertLess(abs(hi - f), 0.01)

    def test_buried_drops_less_than_open_fraction(self):
        for a in (10.0, 20.0):
            lo, hi, rs = self.h.prediction_band(self.ds["buried150"], a)
            self.assertGreater(lo, 1.0 - math.sin(math.radians(a)))
            self.assertLess(hi, 1.0)
            self.assertEqual(rs, sorted(rs, reverse=True))   # longer lambda -> lower

    def test_zero_horizon_is_one(self):
        self.assertAlmostEqual(self.h.predicted_ratio(self.ds["buried150"], 0.0, 200.0),
                               1.0, places=12)

    def test_mode_auto(self):
        self.assertEqual(self.h.mode_for(self.ds["al19"], "auto"), "f0.2")
        self.assertEqual(self.h.mode_for(self.ds["buried150"], "auto"), "beam")
        self.assertEqual(self.h.mode_for(self.ds["al19"], "beam"), "beam")


if __name__ == "__main__":
    unittest.main()
