"""Guard for paper/spe_lowE_sensitivity.py: its 'base' variant must be exactly the
GUI fold, and the variants may only change the 10-15 MeV slice. Laptop-safe."""
import importlib.util
import unittest
from pathlib import Path

from lunarsim import dosimetry

_p = Path(__file__).resolve().parent.parent.parent / "paper" / "spe_lowE_sensitivity.py"
_spec = importlib.util.spec_from_file_location("spe_lowE_sensitivity", _p)
lowE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lowE)


class LowESensitivity(unittest.TestCase):
    def test_base_is_the_gui_weights(self):
        nodes = tuple(dosimetry._load_spe_depth_kernel()["meta"]["nodes_mev"])
        for ev in lowE.EVENTS:
            self.assertEqual(lowE.weights(ev, "base", nodes),
                             dosimetry._spe_loglog_weights(ev, None, None, nodes,
                                                           model="k2021"))

    def test_variants_touch_only_below_fit_floor(self):
        ms = lowE.ms
        for ev in lowE.EVENTS:
            for v in lowE.VARIANTS:
                for E in (15.0, 30.0, 500.0):
                    self.assertEqual(lowE.integral(ev, v, E), ms.k2021_integral(ev, E))
            F10, F15 = ms.k2021_integral(ev, 10.0), ms.k2021_integral(ev, 15.0)
            self.assertEqual(lowE.integral(ev, "cut", 10.0), F15)
            self.assertAlmostEqual((lowE.integral(ev, "double", 10.0) - F15)
                                   / (2 * (F10 - F15)), 1.0, places=12)

    def test_base_matches_assess_spe(self):
        from lunarsim.bridge import WORST_CASE_SPE
        from lunarsim.spec import HabitatSpec, WallLayer

        class R:
            spec = HabitatSpec(name="al", shape="dome", inner_radius_cm=250.0,
                               walls=[WallLayer("aluminium", 20.0)])
        a = dosimetry.assess_spe(R(), WORST_CASE_SPE, skin=False)
        self.assertAlmostEqual(lowE.fold("feb1956", "base", 54.0)["deep"], a.deep_msv,
                               places=9)

    def test_eva_suit_insensitive(self):
        """Behind the EVA suit the extrapolated 10-15 MeV slice stops in the laminate:
        every variant moves skin and BFO by <1% (target-blind, kernel-internal)."""
        z = lowE.suit_walls()[1]
        self.assertAlmostEqual(z, 0.28, delta=0.01)
        for ev in lowE.EVENTS:
            base = lowE.fold(ev, "base", z, lowE.EVA_MATERIAL)
            for v in lowE.VARIANTS[1:]:
                r = lowE.fold(ev, v, z, lowE.EVA_MATERIAL)
                for k in ("skin", "deep"):
                    self.assertAlmostEqual(r[k] / base[k], 1.0, delta=0.01, msg=(ev, v, k))


if __name__ == "__main__":
    unittest.main()
