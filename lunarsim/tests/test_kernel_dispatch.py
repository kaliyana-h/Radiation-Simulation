"""GCR thin-wall kernel dispatch (review 2026-12-08 #2): a material kernel is used only
when its family dominates the whole column AND the areal density is inside its grid."""
import unittest

from lunarsim import dosimetry as d
from lunarsim.spec import HabitatSpec, WallLayer


def _spec(walls, shape="dome", **kw):
    return HabitatSpec(name="t", shape=shape, inner_radius_cm=400.0,
                       walls=[WallLayer(m, t) for m, t in walls], **kw)


def _need(material):
    if not (d._has_gcr_kernel(material) or d._has_perelem_material_kernel(material)):
        raise unittest.SkipTest(f"{material} kernel not shipped")


class Dispatch(unittest.TestCase):
    def test_suit_liner_on_al_dome_stays_aluminium(self):
        _need("evasuit")
        al = _spec([("aluminium", 3.0)])
        lined = _spec([("aluminium", 3.0), ("evasuit", 0.5)])
        self.assertEqual(d._gcr_calibration_material(lined), "aluminium")
        self.assertTrue(d._gcr_thinwall_calibrated(lined))       # Al ~98% of column
        e_al = d.assess_gcr_thinwall(al, phi_MV=400.0).annual_msv
        e_lined = d.assess_gcr_thinwall(lined, phi_MV=400.0).annual_msv
        self.assertLessEqual(e_lined, e_al * 1.001)               # extra mass, no rise

    def test_suit_beyond_grid_is_not_calibrated(self):
        _need("evasuit")
        lo, hi = d._gcr_kernel_grid("evasuit")
        thick = _spec([("evasuit", 1.0)])
        rho = thick.areal_density_gcm2()
        thick = _spec([("evasuit", 1.5 * hi / rho)])
        self.assertGreater(thick.areal_density_gcm2(), hi)
        self.assertEqual(d._gcr_calibration_material(thick), "aluminium")
        self.assertFalse(d._gcr_thinwall_calibrated(thick))
        inside = _spec([("evasuit", 0.5 * hi / rho)])
        self.assertEqual(d._gcr_calibration_material(inside), "evasuit")
        self.assertTrue(d._gcr_thinwall_calibrated(inside))

    def test_thin_poly_liner_stays_aluminium(self):
        _need("polyethylene")
        s = _spec([("aluminium", 3.0), ("polyethylene", 0.3)])     # ~3% poly
        self.assertEqual(d._gcr_calibration_material(s), "aluminium")
        self.assertTrue(d._gcr_thinwall_calibrated(s))
        self.assertEqual(d._gcr_calibration_material(_spec([("polyethylene", 5.0)])),
                         "polyethylene")

    def test_mixed_column_is_indicative(self):
        s = _spec([("aluminium", 1.0), ("polyethylene", 5.0)])     # neither >= 80%
        self.assertEqual(d._gcr_calibration_material(s), "aluminium")
        self.assertFalse(d._gcr_thinwall_calibrated(s))

    def test_column_fraction_counts_buried_overburden(self):
        s = _spec([("polyethylene", 2.0)], shape="buried", burial_depth_cm=5.0)
        f = d._column_family_fraction(s, ("polyethylene",))
        self.assertLess(f, 0.5)                                    # regolith dominates
        self.assertAlmostEqual(f + d._column_family_fraction(s, ("regolith",)), 1.0)
        self.assertEqual(d._gcr_calibration_material(s), "aluminium")
        # the SPE side uses the same helper
        self.assertAlmostEqual(d._spe_family_fraction(s, ("polyethylene",)), f)


if __name__ == "__main__":
    unittest.main()
