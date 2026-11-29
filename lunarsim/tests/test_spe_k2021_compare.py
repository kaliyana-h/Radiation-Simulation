"""paper/spe_k2021_compare.py: legacy King vs shipped Koldobskiy 2021 SPE spectra (no TOPAS)."""
import importlib.util
import math
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "paper"))
_spec = importlib.util.spec_from_file_location(
    "spe_k2021_compare", _REPO / "paper" / "spe_k2021_compare.py")
kc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kc)


class Band(unittest.TestCase):
    def test_break_rigidity_matches_table2(self):
        for gle, (g1, r1, j2, g2, r2, rb_print, _d) in kc.K2021_GLE.items():
            _g0, _r0, rb, _j1 = kc.band_params(g1, r1, j2, g2, r2)
            self.assertAlmostEqual(rb / rb_print, 1.0, delta=0.01, msg=f"GLE {gle}")

    def test_continuous_at_break(self):
        for gle, p in kc.K2021_GLE.items():
            rb = kc.band_params(*p[:5])[2]
            lo, hi = kc.band_integral(rb * (1 - 1e-9), gle), kc.band_integral(rb, gle)
            self.assertAlmostEqual(lo / hi, 1.0, places=6, msg=f"GLE {gle}")

    def test_integral_is_monotone_falling(self):
        for ev in kc.EVENT_GLES:
            f = [kc.k2021_integral(ev, t) for t in (10, 30, 100, 430, 1000, 5000)]
            self.assertTrue(all(a > b > 0 for a, b in zip(f, f[1:])), ev)

    def test_feb_tail_pins_earlier_check(self):
        # 2026-11-27 fluence check: King/K2021 0.89 at >30 MeV, 0.74 at >430, 0.18 at >1 GeV
        for t, want in ((30.0, 0.89), (430.0, 0.74), (1000.0, 0.18)):
            r = kc.king_integral("feb1956", t) / kc.k2021_integral("feb1956", t)
            self.assertAlmostEqual(r, want, delta=0.01, msg=f">{t:g} MeV")

    def test_king_integral_is_legacy_anchor(self):
        for ev in kc.EVENT_GLES:
            self.assertAlmostEqual(kc.king_integral(ev, 30.0) / kc.ms.SPE_EVENTS[ev][1],
                                   1.0, delta=1e-3)


class Fold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = kc.compare()
        cls.nodes = tuple(kc.dosimetry._load_spe_depth_kernel()["meta"]["nodes_mev"])

    def row(self, ev, d):
        return next(r for r in self.rows if r["event"] == ev and r["depth_gcm2"] == d)

    def test_compare_reuses_shipped_k2021(self):
        self.assertIs(kc.k2021_integral, kc.ms.k2021_integral)
        self.assertIs(kc.K2021_GLE, kc.ms.K2021_GLE)

    def test_weights_sum_to_band_fluence(self):
        w = kc.k2021_weights("feb1956", self.nodes)
        tot = sum(x for pts in w for _t, x in pts)
        want = (kc.k2021_integral("feb1956", self.nodes[0])
                - kc.k2021_integral("feb1956", self.nodes[-1]))
        self.assertAlmostEqual(tot / want, 1.0, places=9)

    def test_k2021_side_is_the_gui_fold(self):
        class Spec:
            def areal_density_gcm2(self):
                return 147.5
        from lunarsim.bridge import SPEScenario
        gui = kc.dosimetry.fold_spe(SPEScenario(name="t", event="feb1956", fluence_cm2=1.0), Spec())
        for sh in kc.SHELLS:
            for q in ("D", "N"):
                self.assertAlmostEqual(self.row("feb1956", 147.5)[f"{sh}_{q}_k2021"]
                                       / gui["shells"][sh][q][0], 1.0, places=12)

    def test_ratios_are_sky_independent(self):
        beamed = kc.compare(sky=1.0)
        for a, b in zip(self.rows, beamed):
            self.assertAlmostEqual(a["deep_N_ratio"], b["deep_N_ratio"], places=12)
            self.assertAlmostEqual(b["deep_N_k2021"], 2 * a["deep_N_k2021"], places=15)

    def test_feb_hard_tail_understated_at_depth(self):
        self.assertGreater(self.row("feb1956", 147.5)["deep_D_ratio"], 1.5)
        self.assertLess(self.row("feb1956", 10.0)["deep_D_ratio"], 1.0)

    def test_aug_soft_event_overstated_behind_walls(self):
        for d in (10.0, 54.0, 147.5):
            self.assertLess(self.row("aug1972", d)["deep_N_ratio"], 0.9, msg=d)

    def test_worst_event_at_depth_unchanged(self):
        for d in (20.0, 54.0, 147.5, 200.0):
            for m in ("king", "k2021"):
                v = {ev: self.row(ev, d)[f"deep_N_{m}"] for ev in kc.EVENT_GLES}
                self.assertEqual(max(v, key=v.get), "feb1956", msg=(d, m))


if __name__ == "__main__":
    unittest.main()
