"""Review 2026-12-08 #5/#6: kernel E error interpolation and the systematic band
surfaced (tooltip + Dose Analysis row) with an honest ± footnote."""
import math
import unittest

from lunarsim import dosimetry as d
from lunarsim.spec import HabitatSpec, WallLayer, MATERIALS


def _al(t_cm):
    return HabitatSpec(name="al", shape="dome", inner_radius_cm=400.0,
                       walls=[WallLayer("aluminium", t_cm)])


def _grid():
    import json
    K = json.loads(d._GCR_THINWALL_KERNEL_PERELEM.read_text())
    return sorted(p["wall_gcm2"] for p in K["points"])


class EvarInterpolation(unittest.TestCase):
    def setUp(self):
        if not d._has_perelem_kernel():
            raise unittest.SkipTest("per-element kernel not shipped")
        self.rho = MATERIALS["aluminium"]["density"]

    def _fold(self, ad):
        return d.fold_gcr_thinwall(_al(ad / self.rho), phi_MV=400.0)

    def _rel(self, f):
        return f["sem_E_sv_s"] / f["E_sv_s"]

    def test_mid_interval_follows_relative_quadrature(self):
        g = [x for x in _grid() if x > 0]
        lo, hi = g[-2], g[-1]                           # 20 -> 50
        flo, fhi = self._fold(lo), self._fold(hi)
        ad = math.sqrt(lo * hi)                         # t = 0.5 in log
        f = self._fold(ad)
        r = math.sqrt(0.25 * self._rel(flo) ** 2 + 0.25 * self._rel(fhi) ** 2)
        self.assertAlmostEqual(self._rel(f), r, places=6)
        # independent anchors: mid-interval error is below either anchor's
        self.assertLess(self._rel(f), max(self._rel(flo), self._rel(fhi)))

    def test_anchor_error_unchanged(self):
        g = [x for x in _grid() if x > 0]
        f = self._fold(g[-1])
        self.assertGreater(f["sem_E_sv_s"], 0.0)
        eps = self._fold(g[-1] * (1 - 1e-9))           # just inside the interval
        self.assertAlmostEqual(self._rel(eps), self._rel(f), places=5)


class BandSurfaced(unittest.TestCase):
    def test_tooltip_names_phi_and_terms(self):
        from lunarsim import gui
        from lunarsim.headline_context import systematic_band
        band = systematic_band(30.0, "flood")
        tip = gui._band_tooltip(150.0, band)
        self.assertIn("φ", tip)
        self.assertIn("systematic", tip)
        for t in band["terms"]:
            self.assertIn(t["label"], tip)

    def test_footnote_no_longer_claims_mc_only(self):
        import inspect
        from lunarsim import gui
        src = inspect.getsource(gui)
        self.assertNotIn("Monte Carlo statistics only", src)
        self.assertNotIn("MC ± is statistics only", src)


if __name__ == "__main__":
    unittest.main()
