"""Regression tests for the lunarsim pipeline -- the software invariants, not the
physics. These pin the parts that a silent edit could break without TOPAS ever
being run: the crew-skin dose fold, the per-shape scorer/geometry emission, the
lining volume formulas, and the CSV parsing.

Zero-dependency by design (stdlib unittest only), so it runs on any workshop
machine with no install step:

    cd ~/topas && python3 -m unittest discover -s lunarsim/tests -v
    # or, from anywhere:
    PYTHONPATH=~/topas python3 -m unittest lunarsim.tests.test_pipeline -v

No TOPAS, no G4 data, no network -- pure Python, sub-second. Physics validation
(cross-shape A/B, depth-dose sweeps, external anchoring) lives elsewhere; this
file only asserts the interface computes what it claims.
"""

import dataclasses
import json
import math
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

# Make `lunarsim` importable when run as a bare file from the tests dir.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lunarsim.spec import HabitatSpec, WallLayer, MATERIALS
from lunarsim import geometry, bridge, dosimetry


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _restore_perelement_model(saved):
    """Put LUNARSIM_GCR_PERELEMENT back exactly as a test found it. An unset env
    means the module default ('perelement'), so pop it rather than writing 'none'
    -- writing 'none' leaked the legacy model into every later test module."""
    if saved is None:
        os.environ.pop("LUNARSIM_GCR_PERELEMENT", None)
        dosimetry._load_make_source.cache_clear()
        dosimetry._calibration_factor.cache_clear()
    else:
        dosimetry.set_perelement_model(saved)


def _cyl_spec(inner=300.0):
    return HabitatSpec(name="c", shape="cylinder", inner_radius_cm=inner,
                       walls=[WallLayer("polyethylene", 10.0),
                              WallLayer("aluminium", 5.0),
                              WallLayer("regolith", 70.0)])


def _quon_spec(inner=300.0):
    return HabitatSpec(name="q", shape="quonset", inner_radius_cm=inner,
                       walls=[WallLayer("polyethylene", 10.0),
                              WallLayer("aluminium", 5.0),
                              WallLayer("regolith", 70.0)])


def _dome_spec(inner=300.0):
    return HabitatSpec(name="d", shape="dome", inner_radius_cm=inner,
                       walls=[WallLayer("polyethylene", 10.0),
                              WallLayer("regolith", 70.0)])


def _buried_spec(inner=300.0, burial=100.0):
    # ceiling stack only (sides/floor are native regolith); overburden on top
    return HabitatSpec(name="b", shape="buried", inner_radius_cm=inner,
                       burial_depth_cm=burial,
                       walls=[WallLayer("polyethylene", 10.0),
                              WallLayer("aluminium", 5.0),
                              WallLayer("regolith", 70.0)])


def _ge_param(text, name, param):
    """Pull a numeric d:Ge/<name>/<param> value out of emitted geometry text."""
    m = re.search(rf'Ge/{name}/{param}\s*=\s*(-?[\d.]+)', text)
    return float(m.group(1)) if m else None


# --------------------------------------------------------------------------
# spec-level figures of merit
# --------------------------------------------------------------------------
class TestSpec(unittest.TestCase):
    def test_areal_density_is_sum_rho_t(self):
        spec = _cyl_spec()
        expect = (MATERIALS["polyethylene"]["density"] * 10.0
                  + MATERIALS["aluminium"]["density"] * 5.0
                  + MATERIALS["regolith"]["density"] * 70.0)
        self.assertAlmostEqual(spec.areal_density_gcm2(), expect, places=9)

    def test_outer_radius_is_inner_plus_wall(self):
        spec = _cyl_spec()
        self.assertAlmostEqual(spec.outer_radius_cm,
                               spec.inner_radius_cm + spec.total_wall_cm, places=9)

    def test_layer_radii_are_contiguous(self):
        spec = _cyl_spec()
        radii = spec.layer_radii_cm()
        self.assertAlmostEqual(radii[0][0], spec.inner_radius_cm, places=9)
        for (a_lo, a_hi), (b_lo, b_hi) in zip(radii, radii[1:]):
            self.assertAlmostEqual(a_hi, b_lo, places=9)  # no gap / overlap
        self.assertAlmostEqual(radii[-1][1], spec.outer_radius_cm, places=9)

    def test_effective_height_defaults_by_shape(self):
        # the contract the GUI length control relies on: leave height_cm unset and
        # each shape resolves its own axial-length default.
        self.assertEqual(_cyl_spec(inner=300.0).effective_height_cm, 300.0)   # = radius
        self.assertEqual(_quon_spec(inner=300.0).effective_height_cm, 900.0)  # = 3*radius
        self.assertEqual(_dome_spec(inner=300.0).effective_height_cm, 300.0)  # = radius

    def test_quonset_length_default_is_capped(self):
        # a very wide tunnel must not run its ends outside the ~9 m GCR source dome
        self.assertEqual(_quon_spec(inner=600.0).effective_height_cm, 1200.0)  # min(3*600, 1200)

    def test_explicit_height_overrides_default(self):
        spec = HabitatSpec(name="c", shape="cylinder", inner_radius_cm=300.0,
                           height_cm=800.0,
                           walls=[WallLayer("aluminium", 5.0)])
        self.assertEqual(spec.effective_height_cm, 800.0)   # honoured verbatim

    def test_buried_areal_density_includes_overburden(self):
        # the buried headline's dominant shield is the regolith heaped on the
        # ceiling: areal density = engineered ceiling stack + rho_reg * depth.
        spec = _buried_spec(burial=150.0)
        ceiling = (MATERIALS["polyethylene"]["density"] * 10.0
                   + MATERIALS["aluminium"]["density"] * 5.0
                   + MATERIALS["regolith"]["density"] * 70.0)
        expect = ceiling + MATERIALS["regolith"]["density"] * 150.0
        self.assertAlmostEqual(spec.areal_density_gcm2(), expect, places=9)
        # deeper burial -> strictly more shielding
        self.assertGreater(_buried_spec(burial=200.0).areal_density_gcm2(),
                           _buried_spec(burial=100.0).areal_density_gcm2())

    def test_buried_shell_mass_counts_ceiling_only(self):
        # only the launched engineered ceiling is mass; the in-situ regolith
        # (sides, floor, overburden) costs nothing to lift, so burial depth must
        # NOT change the launched mass.
        spec = _buried_spec(inner=300.0, burial=150.0)
        expect = sum(MATERIALS[w.material]["density"]
                     * math.pi * spec.inner_radius_cm**2 * w.thickness_cm
                     for w in spec.walls) / 1000.0
        self.assertAlmostEqual(spec.shell_mass_kg(), expect, places=6)
        self.assertAlmostEqual(_buried_spec(burial=300.0).shell_mass_kg(),
                               spec.shell_mass_kg(), places=6)

    def test_buried_effective_height_defaults_to_radius(self):
        self.assertEqual(_buried_spec(inner=300.0).effective_height_cm, 300.0)

    def test_buried_validate_rejects_nonpositive_depth(self):
        with self.assertRaises(ValueError):
            _buried_spec(burial=0.0).validate()

    def test_buried_burial_depth_round_trips(self):
        spec = _buried_spec(burial=175.0)
        back = HabitatSpec.from_dict(spec.to_dict())
        self.assertEqual(back.shape, "buried")
        self.assertAlmostEqual(back.burial_depth_cm, 175.0, places=9)


# --------------------------------------------------------------------------
# size-envelope guard: oversized designs self-flag their gauge extrapolation
# --------------------------------------------------------------------------
class TestGaugeSizeFlag(unittest.TestCase):
    def test_in_envelope_design_is_ok(self):
        # a 3 m habitat fits inside the fixed 880 cm gauge -> gauge_corr == 1.0
        for spec in (_dome_spec(300.0), _cyl_spec(300.0), _quon_spec(300.0)):
            self.assertAlmostEqual(dosimetry._gauge_corr(spec), 1.0, places=9)
            self.assertEqual(dosimetry.gauge_size_flag(spec), "ok")

    def test_oversized_cylinder_flags_strong(self):
        # an 8.5 m x 6 m drum: enclosing corner ~1160 cm forces the gauge to grow
        # well past the fixed 880 cm reference (gauge_corr ~ 0.56) -> strong.
        spec = HabitatSpec(name="big", shape="cylinder", inner_radius_cm=850.0,
                           height_cm=600.0,
                           walls=[WallLayer("polyethylene", 10.0),
                                  WallLayer("aluminium", 5.0),
                                  WallLayer("regolith", 70.0)])
        self.assertLess(dosimetry._gauge_corr(spec), dosimetry.GAUGE_CORR_STRONG)
        self.assertEqual(dosimetry.gauge_size_flag(spec), "strong")

    def test_footprint_flag_grades_illumination(self):
        # under-illumination guard: keys off the enclosing radius vs the 900 cm
        # illuminated source footprint, independent of the gauge normalisation.
        from lunarsim.bridge import DEFAULT_BEAM_SPOT_CM
        # a 3 m habitat sits well inside the lit disc -> fully sampled.
        self.assertEqual(dosimetry.beam_footprint_flag(_dome_spec(300.0)), "ok")
        # a dome whose outer radius is a hair inside 900 cm -> marginal.
        near = HabitatSpec(name="near", shape="dome", inner_radius_cm=880.0,
                           walls=[WallLayer("aluminium", 1.0)])
        self.assertLessEqual(geometry._enclosing_radius_cm(near), DEFAULT_BEAM_SPOT_CM)
        self.assertEqual(dosimetry.beam_footprint_flag(near), "marginal")
        # a 9.5 m dome pokes past the footprint -> under-sampled ('over').
        big = HabitatSpec(name="big", shape="dome", inner_radius_cm=950.0,
                          walls=[WallLayer("aluminium", 5.0)])
        self.assertGreater(geometry._enclosing_radius_cm(big), DEFAULT_BEAM_SPOT_CM)
        self.assertEqual(dosimetry.beam_footprint_flag(big), "over")

    def test_thresholds_are_monotone(self):
        # ordering the display relies on: ok >= MILD > mild band >= STRONG > strong
        self.assertGreater(dosimetry.GAUGE_CORR_MILD, dosimetry.GAUGE_CORR_STRONG)
        boundary = HabitatSpec(name="edge", shape="cylinder",
                               inner_radius_cm=300.0, height_cm=300.0,
                               walls=[WallLayer("regolith", 70.0)])
        # a mid-size design lands in exactly one of the three buckets
        self.assertIn(dosimetry.gauge_size_flag(boundary), ("ok", "mild", "strong"))


# --------------------------------------------------------------------------
# scorer emission is shape-specific
# --------------------------------------------------------------------------
class TestScorerEmission(unittest.TestCase):
    def test_base_scorers_always_present(self):
        for spec in (_dome_spec(), _cyl_spec(), _quon_spec(), _buried_spec()):
            sc = geometry.build_scorers(spec)
            for tok in ("SkinDose", "SkinDoseEq", "PhantomDose", "PhantomDoseEq",
                        "InsideWallFluence", "OutsideWallFluence"):
                self.assertIn(tok, sc, f"{tok} missing for {spec.shape}")

    def test_neutron_lineage_scorer_on_crewskin_every_shape(self):
        # The secondary-neutron dose fraction is a CrewSkin twin present for all
        # shapes (dome included -- it has no secondary lining but does have CrewSkin).
        for spec in (_dome_spec(), _cyl_spec(), _quon_spec(), _buried_spec()):
            sc = geometry.build_scorers(spec)
            self.assertIn('Sc/SkinDoseEqNeutron/Quantity   = "DoseEquivalent_ICRP_Neutron"',
                          sc, f"neutron scorer missing for {spec.shape}")
            self.assertIn('Sc/SkinDoseEqNeutron/Component  = "CrewSkin"', sc)
            self.assertIn('Sc/SkinDoseEqNeutron/OutputFile = "skin_doseeq_neutron"', sc)

    def test_entry_channel_scorers_on_crewskin_every_shape(self):
        # LND-style absorbed split: two EntryChannelDose twins of SkinDose.
        for spec in (_dome_spec(), _cyl_spec(), _quon_spec(), _buried_spec()):
            sc = geometry.build_scorers(spec)
            for name, chan, out in (("SkinDoseNeutral", "Neutral", "skin_dose_neutral"),
                                    ("SkinDoseNeutronAbs", "Neutron", "skin_dose_neutron_abs")):
                self.assertIn(f'Sc/{name}/Quantity   = "EntryChannelDose"', sc,
                              f"{name} missing for {spec.shape}")
                self.assertIn(f'Sc/{name}/Component  = "CrewSkin"', sc)
                self.assertIn(f'Sc/{name}/Channel    = "{chan}"', sc)
                self.assertIn(f'Sc/{name}/OutputFile = "{out}"', sc)

    def test_cylinder_gets_roof_scorers_only(self):
        sc = geometry.build_scorers(_cyl_spec())
        self.assertIn('Sc/RoofDose/Component  = "CrewRoof"', sc)
        self.assertIn('Sc/RoofDoseEq/Component  = "CrewRoof"', sc)
        self.assertNotIn("CapADose", sc)
        self.assertNotIn("CapBDose", sc)

    def test_buried_gets_roof_scorers_only(self):
        # buried reuses the cylinder's flat-ceiling roof lining, so it gets the
        # CrewRoof scorers and none of the quonset cap scorers.
        sc = geometry.build_scorers(_buried_spec())
        self.assertIn('Sc/RoofDose/Component  = "CrewRoof"', sc)
        self.assertIn('Sc/RoofDoseEq/Component  = "CrewRoof"', sc)
        self.assertNotIn("CapADose", sc)
        self.assertNotIn("CapBDose", sc)

    def test_quonset_gets_cap_scorers_only(self):
        sc = geometry.build_scorers(_quon_spec())
        self.assertIn('Sc/CapADose/Component  = "CrewCapA"', sc)
        self.assertIn('Sc/CapBDose/Component  = "CrewCapB"', sc)
        self.assertIn('Sc/CapADoseEq/Component  = "CrewCapA"', sc)
        self.assertIn('Sc/CapBDoseEq/Component  = "CrewCapB"', sc)
        self.assertNotIn("RoofDose", sc)

    def test_dome_gets_no_secondary_scorers(self):
        sc = geometry.build_scorers(_dome_spec())
        for tok in ("RoofDose", "CapADose", "CapBDose"):
            self.assertNotIn(tok, sc)

    def test_ion_filter_applied_when_requested(self):
        base = geometry.build_scorers(_cyl_spec(), ion_z=0, ion_a=0)
        self.assertNotIn("OnlyIncludeParticlesOfAtomicNumber", base)
        z = geometry.build_scorers(_cyl_spec(), ion_z=26, ion_a=0)
        self.assertIn("OnlyIncludeParticlesOfAtomicNumber = 26", z)
        self.assertNotIn("OnlyIncludeParticlesOfAtomicMass", z)
        za = geometry.build_scorers(_cyl_spec(), ion_z=26, ion_a=56)
        self.assertIn("OnlyIncludeParticlesOfAtomicNumber = 26", za)
        self.assertIn("OnlyIncludeParticlesOfAtomicMass = 56", za)


# --------------------------------------------------------------------------
# geometry emission: components present + non-overlap invariants
# --------------------------------------------------------------------------
class TestGeometryEmission(unittest.TestCase):
    def test_cylinder_has_roof_lining_and_side_lining(self):
        geo = geometry.build_geometry(_cyl_spec())
        self.assertIn("CrewRoof", geo)
        self.assertIn("CrewSkin", geo)

    def test_cylinder_roof_disc_clears_inner_fluence_shell(self):
        # The regression that bit us: the roof disc must NOT overlap InnerShell.
        # CrewRoof RMax (inner-6) must sit strictly inside InnerShell RMin (inner-5).
        geo = geometry.build_geometry(_cyl_spec())
        roof_rmax = _ge_param(geo, "CrewRoof", "RMax")
        inner_shell_rmin = _ge_param(geo, "InnerShell", "RMin")
        self.assertIsNotNone(roof_rmax)
        self.assertLess(roof_rmax, inner_shell_rmin)

    def test_cylinder_side_lining_butts_against_wall(self):
        geo = geometry.build_geometry(_cyl_spec())
        skin_rmax = _ge_param(geo, "CrewSkin", "RMax")
        wall0_rmin = _ge_param(geo, "Wall0", "RMin")
        self.assertAlmostEqual(skin_rmax, wall0_rmin, places=6)  # lining meets wall

    def test_quonset_has_both_end_cap_linings_and_bulkheads(self):
        geo = geometry.build_geometry(_quon_spec())
        for name in ("CrewCapA", "CrewCapB", "CapPos0", "CapNeg0", "CrewSkin"):
            self.assertIn(name, geo, f"{name} missing from quonset geometry")

    def test_quonset_cap_linings_on_opposite_ends(self):
        geo = geometry.build_geometry(_quon_spec())
        ya = _ge_param(geo, "CrewCapA", "TransY")
        yb = _ge_param(geo, "CrewCapB", "TransY")
        self.assertIsNotNone(ya)
        self.assertIsNotNone(yb)
        self.assertAlmostEqual(ya, -yb, places=6)   # symmetric about mid-tunnel
        self.assertGreater(abs(ya), 0.0)

    def test_dome_has_no_roof_or_cap_components(self):
        geo = geometry.build_geometry(_dome_spec())
        for name in ("CrewRoof", "CrewCapA", "CrewCapB"):
            self.assertNotIn(name, geo)

    def test_buried_has_ceiling_caps_berm_overburden_and_roof(self):
        # the defining buried components: an engineered ceiling cap per layer, the
        # native regolith side berm, the variable overburden disc, and the reused
        # cylinder roof/side crew linings.
        geo = geometry.build_geometry(_buried_spec())
        for name in ("Cap0", "Cap1", "Cap2", "SideBerm", "Overburden",
                     "CrewRoof", "CrewSkin"):
            self.assertIn(name, geo, f"{name} missing from buried geometry")
        # sides are native regolith, not the user's stack -> no Wall{i} barrels
        self.assertNotIn("Ge/Wall0/Type", geo)

    def test_buried_overburden_sits_above_ceiling(self):
        # the overburden disc (dominant shield) must be stacked strictly above the
        # engineered ceiling, and deeper burial pushes it higher.
        spec = _buried_spec(burial=100.0)
        geo = geometry.build_geometry(spec)
        over_z = _ge_param(geo, "Overburden", "TransZ")
        cap0_z = _ge_param(geo, "Cap0", "TransZ")
        self.assertIsNotNone(over_z)
        self.assertGreater(over_z, cap0_z)
        deeper = _ge_param(geometry.build_geometry(_buried_spec(burial=200.0)),
                           "Overburden", "TransZ")
        self.assertGreater(deeper, over_z)

    def test_buried_roof_disc_clears_inner_fluence_shell(self):
        # same non-overlap invariant as the cylinder: roof RMax (inner-6) stays
        # strictly inside InnerShell RMin (inner-5).
        geo = geometry.build_geometry(_buried_spec())
        self.assertLess(_ge_param(geo, "CrewRoof", "RMax"),
                        _ge_param(geo, "InnerShell", "RMin"))

    def test_outer_gauge_clears_every_solid(self):
        # The standardised hemispherical OuterShell gauge must ENCLOSE the whole
        # habitat: its RMin has to exceed the farthest corner of every emitted wall
        # / cap solid. A gauge that slices a solid is a fatal TOPAS geometry overlap
        # (this exact bug shipped once: the cap top stacks OUTWARD above the barrel
        # by the full wall thickness, and a barrel-rim-sized gauge cut through Cap2).
        # Corner of a sphere shell = RMax; of a cylinder/cap = hypot(RMax, |off|+HL)
        # where off is TransZ (cylinder) or TransY (quonset, length axis after RotX).
        for spec in (_dome_spec(), _cyl_spec(), _quon_spec(), _buried_spec()):
            geo = geometry.build_geometry(spec)
            rmin = _ge_param(geo, "OuterShell", "RMin")
            self.assertIsNotNone(rmin, f"{spec.shape}: no OuterShell gauge emitted")
            names = re.findall(r'Ge/(\w+)/Type', geo)
            for name in names:
                if name in ("OuterShell", "InnerShell", "World"):
                    continue
                rmax = _ge_param(geo, name, "RMax")
                if rmax is None:
                    continue
                hl = _ge_param(geo, name, "HL")
                if hl is None:                       # sphere shell (wall / phantom)
                    corner = rmax
                else:                                # cylinder barrel or flat cap
                    off = abs(_ge_param(geo, name, "TransZ") or 0.0) \
                        + abs(_ge_param(geo, name, "TransY") or 0.0)
                    corner = math.hypot(rmax, off + hl)
                self.assertGreater(
                    rmin, corner,
                    f"{spec.shape}: gauge RMin={rmin:.1f} does not clear "
                    f"{name} corner={corner:.1f} (overlap)")


# --------------------------------------------------------------------------
# source-dome sizing: BeamRadius must always clear the outer fluence gauge
# --------------------------------------------------------------------------
class TestBeamRadiusSizing(unittest.TestCase):
    """The GCR sources are parallel beams fired inward from distance BeamRadius;
    a gauge point is only illuminated when BeamRadius exceeds its along-axis
    projection. If BeamRadius <= gauge radius rg the top of the gauge falls above
    the source plane, fluence_outside collapses, and the dose inflates (the tall/
    thick-cylinder corner). beam_radius_for must keep BeamRadius > rg everywhere."""

    def test_validated_envelope_stays_at_default(self):
        # every design inside the calibrated envelope keeps the anchored 1400 cm
        # dome, so the validated dose numbers are unchanged.
        for spec in (_dome_spec(750.0), _cyl_spec(750.0), _quon_spec(750.0),
                     _dome_spec(300.0)):
            self.assertEqual(bridge.beam_radius_for(spec),
                             bridge.DEFAULT_BEAM_RADIUS_CM,
                             f"{spec.shape} r={spec.inner_radius_cm} moved off 1400")

    def test_beam_radius_clears_gauge_across_full_gui_envelope(self):
        # sweep the whole reachable GUI envelope (inner 1.5-8 m, walls to 3 m) for
        # all three shapes: BeamRadius must strictly exceed the outer gauge radius.
        for shape in ("dome", "cylinder", "quonset"):
            for inner in (150.0, 300.0, 500.0, 750.0, 800.0):
                for wt in (10.0, 85.0, 150.0, 250.0, 300.0):
                    spec = HabitatSpec(name="s", shape=shape, inner_radius_cm=inner,
                                       walls=[WallLayer("regolith", wt)])
                    rg = geometry._outer_gauge_radius(spec)
                    br = bridge.beam_radius_for(spec)
                    self.assertGreater(
                        br, rg,
                        f"{shape} inner={inner} wall={wt}: BeamRadius {br:.0f} "
                        f"does not clear gauge rg={rg:.0f} (fluence collapse)")

    def test_oversized_cylinder_grows_beam_radius(self):
        # the corner the audit flagged: a large thick cylinder whose gauge exceeds
        # the default 1400 must push BeamRadius out past it, not stay pinned at 1400.
        spec = HabitatSpec(name="big", shape="cylinder", inner_radius_cm=800.0,
                           walls=[WallLayer("regolith", 250.0)])
        rg = geometry._outer_gauge_radius(spec)
        br = bridge.beam_radius_for(spec)
        self.assertGreater(rg, bridge.DEFAULT_BEAM_RADIUS_CM)   # precondition: it breaks
        self.assertGreater(br, rg)                              # and the fix clears it

    def test_world_contains_the_grown_source_dome(self):
        # world must still enclose the enlarged source ring for oversized designs.
        spec = HabitatSpec(name="big", shape="cylinder", inner_radius_cm=800.0,
                           walls=[WallLayer("regolith", 300.0)])
        br = bridge.beam_radius_for(spec)
        half = bridge._world_half_cm(spec, br, bridge.DEFAULT_BEAM_SPOT_CM)
        source_reach = math.hypot(br, bridge.DEFAULT_BEAM_SPOT_CM)
        self.assertGreater(half, source_reach)


# --------------------------------------------------------------------------
# lining volume formulas (drive the mass weighting)
# --------------------------------------------------------------------------
class TestVolumes(unittest.TestCase):
    def test_cylinder_volumes_match_closed_form(self):
        spec = _cyl_spec()
        v_wall, v_roof = bridge._crewskin_volumes_cm3(spec)
        inner, H = spec.inner_radius_cm, spec.effective_height_cm
        self.assertAlmostEqual(
            v_wall, math.pi * (inner**2 - (inner - 2.0)**2) * H, places=3)
        self.assertAlmostEqual(
            v_roof, math.pi * (inner - 6.0)**2 * 2.0, places=3)

    def test_quonset_volumes_match_closed_form(self):
        spec = _quon_spec()
        v_arch, v_cap = bridge._quonset_skin_volumes_cm3(spec)
        inner, length = spec.inner_radius_cm, spec.effective_height_cm
        self.assertAlmostEqual(
            v_arch, 0.5 * math.pi * (inner**2 - (inner - 2.0)**2) * length, places=3)
        self.assertAlmostEqual(
            v_cap, 0.5 * math.pi * (inner - 6.0)**2 * 2.0, places=3)


# --------------------------------------------------------------------------
# the crew-skin dose fold -- the headline math
# --------------------------------------------------------------------------
class TestFold(unittest.TestCase):
    SECONDARY_KEYS = ("roof_dose_gy", "roof_doseeq_sv",
                      "capa_dose_gy", "capa_doseeq_sv",
                      "capb_dose_gy", "capb_doseeq_sv")

    def _base(self, skin_d, skin_de):
        d = {"skin_dose_gy": skin_d, "skin_doseeq_sv": skin_de,
             "dose_gy": 1.0, "phantom_doseeq_sv": 1.0,
             "fluence_inside": 1.0, "fluence_outside": 1.0}
        for k in self.SECONDARY_KEYS:
            d[k] = None
        return d

    def test_cylinder_fold_is_mass_weighted_mean(self):
        spec = _cyl_spec()
        v_wall, v_roof = bridge._crewskin_volumes_cm3(spec)
        res = self._base(5.0e-13, 1.0e-12)
        res["roof_dose_gy"] = 6.0e-13
        res["roof_doseeq_sv"] = 1.3e-12
        bridge._fold_secondary_into_skin(spec, res)
        self.assertAlmostEqual(
            res["skin_dose_gy"],
            (5.0e-13 * v_wall + 6.0e-13 * v_roof) / (v_wall + v_roof), places=25)
        self.assertAlmostEqual(
            res["skin_doseeq_sv"],
            (1.0e-12 * v_wall + 1.3e-12 * v_roof) / (v_wall + v_roof), places=24)

    def test_buried_folds_roof_like_cylinder(self):
        # buried reuses the cylinder barrel + flat-roof lining, so the roof folds
        # into the skin dose by the identical mass-weighted mean.
        spec = _buried_spec()
        v_wall, v_roof = bridge._crewskin_volumes_cm3(spec)
        res = self._base(5.0e-13, 1.0e-12)
        res["roof_dose_gy"] = 6.0e-13
        res["roof_doseeq_sv"] = 1.3e-12
        bridge._fold_secondary_into_skin(spec, res)
        self.assertAlmostEqual(
            res["skin_dose_gy"],
            (5.0e-13 * v_wall + 6.0e-13 * v_roof) / (v_wall + v_roof), places=25)
        self.assertAlmostEqual(
            res["skin_doseeq_sv"],
            (1.0e-12 * v_wall + 1.3e-12 * v_roof) / (v_wall + v_roof), places=24)

    def test_quonset_folds_both_caps(self):
        spec = _quon_spec()
        v_arch, v_cap = bridge._quonset_skin_volumes_cm3(spec)
        res = self._base(5.0e-13, 1.0e-12)
        res["capa_dose_gy"], res["capa_doseeq_sv"] = 6.0e-13, 1.30e-12
        res["capb_dose_gy"], res["capb_doseeq_sv"] = 6.2e-13, 1.35e-12
        bridge._fold_secondary_into_skin(spec, res)
        exp = (5.0e-13 * v_arch + 6.0e-13 * v_cap + 6.2e-13 * v_cap) / (v_arch + 2 * v_cap)
        self.assertAlmostEqual(res["skin_dose_gy"], exp, places=25)

    def test_dome_fold_is_noop(self):
        spec = _dome_spec()
        res = self._base(5.0e-13, 1.0e-12)
        bridge._fold_secondary_into_skin(spec, res)
        self.assertEqual(res["skin_dose_gy"], 5.0e-13)
        self.assertEqual(res["skin_doseeq_sv"], 1.0e-12)

    def test_secondary_keys_always_popped(self):
        # RunResult(**results) must never see stray roof_/cap_ kwargs, for any shape.
        for spec in (_dome_spec(), _cyl_spec(), _quon_spec(), _buried_spec()):
            res = self._base(5.0e-13, 1.0e-12)
            if spec.shape in ("cylinder", "buried"):
                res["roof_dose_gy"] = res["roof_doseeq_sv"] = 6.0e-13
            elif spec.shape == "quonset":
                res["capa_dose_gy"] = res["capb_dose_gy"] = 6.0e-13
            bridge._fold_secondary_into_skin(spec, res)
            for k in self.SECONDARY_KEYS:
                self.assertNotIn(k, res, f"{k} leaked for {spec.shape}")

    def test_missing_secondary_csv_drops_out_per_quantity(self):
        # If a secondary produced a dose CSV but not a doseeq CSV (or vice versa),
        # the present quantity still folds and the missing one is untouched -- one
        # missing file must not corrupt the other quantity.
        spec = _cyl_spec()
        v_wall, v_roof = bridge._crewskin_volumes_cm3(spec)
        res = self._base(5.0e-13, 1.0e-12)
        res["roof_dose_gy"] = 6.0e-13     # dose present
        res["roof_doseeq_sv"] = None      # doseeq missing
        bridge._fold_secondary_into_skin(spec, res)
        self.assertAlmostEqual(
            res["skin_dose_gy"],
            (5.0e-13 * v_wall + 6.0e-13 * v_roof) / (v_wall + v_roof), places=25)
        self.assertEqual(res["skin_doseeq_sv"], 1.0e-12)  # unchanged

    def test_fold_is_bounded_by_component_values(self):
        # A mass-weighted mean must lie between the min and max of its inputs.
        spec = _cyl_spec()
        res = self._base(4.0e-13, 8.0e-13)
        res["roof_dose_gy"] = 9.0e-13
        res["roof_doseeq_sv"] = 2.0e-12
        bridge._fold_secondary_into_skin(spec, res)
        self.assertGreaterEqual(res["skin_dose_gy"], 4.0e-13)
        self.assertLessEqual(res["skin_dose_gy"], 9.0e-13)


# --------------------------------------------------------------------------
# CSV scalar parsing
# --------------------------------------------------------------------------
class TestCsvParsing(unittest.TestCase):
    def test_reads_last_field_and_skips_comments(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text("# TOPAS scorer header\n"
                         "# Sum : DoseToMedium ( Gy )\n"
                         "0, 0, 0, 5.25e-13\n")
            self.assertAlmostEqual(bridge._read_scalar_csv(p), 5.25e-13, places=25)

    def test_missing_file_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(bridge._read_scalar_csv(Path(d) / "nope.csv"))

    def test_parse_results_maps_csvs_and_missing_to_none(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "skin_dose.csv").write_text("# h\n0, 3.0e-13\n")
            (run / "roof_dose.csv").write_text("# h\n0, 4.0e-13\n")
            out = bridge.parse_results(run)
            self.assertAlmostEqual(out["skin_dose_gy"], 3.0e-13, places=25)
            self.assertAlmostEqual(out["roof_dose_gy"], 4.0e-13, places=25)
            self.assertIsNone(out["skin_doseeq_sv"])   # file absent
            self.assertIsNone(out["capa_dose_gy"])     # file absent

    def test_parse_results_maps_neutron_doseeq_csv(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "skin_doseeq_neutron.csv").write_text("# h\n0, 3.7e-13\n")
            out = bridge.parse_results(run)
            self.assertAlmostEqual(out["skin_doseeq_neutron_sv"], 3.7e-13, places=25)

    def test_entry_channel_csvs_become_skin_fractions(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "skin_dose.csv").write_text("# h\n0, 4.0e-13\n")
            (run / "skin_dose_neutral.csv").write_text("# h\n0, 1.0e-13\n")
            (run / "skin_dose_neutron_abs.csv").write_text("# h\n0, 6.0e-14\n")
            out = bridge.parse_results(run)
            bridge._pop_entry_channel_fractions(out)
            self.assertAlmostEqual(out["neutral_dose_fraction"], 0.25, places=12)
            self.assertAlmostEqual(out["neutron_abs_fraction"], 0.15, places=12)
            self.assertNotIn("skin_dose_neutral_gy", out)
            self.assertNotIn("skin_dose_neutron_abs_gy", out)
            # the produced keys must be RunResult fields
            import dataclasses
            fields = {f.name for f in dataclasses.fields(bridge.RunResult)}
            self.assertLessEqual({"neutral_dose_fraction", "neutron_abs_fraction"}, fields)

    def test_entry_channel_missing_csvs_give_none(self):
        # older builds without the EntryChannelDose extension write no CSV
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "skin_dose.csv").write_text("# h\n0, 4.0e-13\n")
            out = bridge.parse_results(run)
            bridge._pop_entry_channel_fractions(out)
            self.assertIsNone(out["neutral_dose_fraction"])
            self.assertIsNone(out["neutron_abs_fraction"])


class TestSiDetector(unittest.TestCase):
    """Harness-only thin Si detector: off by default (production geometry and
    scorers unchanged); on, it takes the wall face and its doses come back as
    ratios to the skin dose."""

    def setUp(self):
        self._saved = os.environ.pop(geometry.SI_DETECTOR_ENV, None)

    def tearDown(self):
        os.environ.pop(geometry.SI_DETECTOR_ENV, None)
        if self._saved is not None:
            os.environ[geometry.SI_DETECTOR_ENV] = self._saved

    def test_off_by_default(self):
        spec = _dome_spec()
        self.assertEqual(geometry.si_detector_um(), 0.0)
        self.assertNotIn("SiDetector", geometry.build_geometry(spec))
        self.assertNotIn("SiDetector", geometry.build_scorers(spec))
        self.assertIn("d:Ge/CrewSkin/RMax         = 300.000 cm", geometry.build_geometry(spec))

    def test_on_places_si_at_wall_face(self):
        os.environ[geometry.SI_DETECTOR_ENV] = "300"
        spec = _dome_spec()
        geo = geometry.build_geometry(spec)
        self.assertIn('s:Ge/SiDetector/Material     = "G4_Si"', geo)
        self.assertIn("d:Ge/SiDetector/RMin         = 299.970 cm", geo)
        self.assertIn("d:Ge/SiDetector/RMax         = 300.000 cm", geo)
        self.assertIn("d:Ge/CrewSkin/RMin         = 297.970 cm", geo)
        self.assertIn("d:Ge/CrewSkin/RMax         = 299.970 cm", geo)
        sc = geometry.build_scorers(spec)
        self.assertIn('s:Sc/SiDose/Component  = "SiDetector"', sc)
        self.assertIn('s:Sc/SiDoseCharged/Channel    = "Charged"', sc)

    def test_non_dome_gets_no_si_scorer(self):
        os.environ[geometry.SI_DETECTOR_ENV] = "300"
        self.assertNotIn("SiDetector", geometry.build_scorers(_buried_spec()))

    def test_bad_value_raises(self):
        os.environ[geometry.SI_DETECTOR_ENV] = "-5"
        with self.assertRaises(ValueError):
            geometry.si_detector_um()

    def test_si_csvs_become_skin_ratios(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "skin_dose.csv").write_text("# h\n0, 4.0e-13\n")
            (run / "si_dose.csv").write_text("# h\n0, 3.2e-13\n")
            (run / "si_dose_charged.csv").write_text("# h\n0, 3.0e-13\n")
            out = bridge.parse_results(run)
            bridge._pop_entry_channel_fractions(out)
            self.assertAlmostEqual(out["si_to_skin_ratio"], 0.8, places=12)
            self.assertAlmostEqual(out["si_charged_to_skin_ratio"], 0.75, places=12)
            self.assertNotIn("si_dose_gy", out)
            import dataclasses
            from lunarsim import jobs
            for cls in (bridge.RunResult, jobs.ConvergedResult, dosimetry.DoseAssessment):
                fields = {f.name for f in dataclasses.fields(cls)}
                self.assertLessEqual({"si_to_skin_ratio", "si_charged_to_skin_ratio"},
                                     fields, cls.__name__)

    def test_assess_composition_weights_si_ratio(self):
        H = dosimetry.GCR_COMPOSITION[0]
        runs = []
        for dose, ratio in ((1.0e-13, 0.9), (3.0e-13, 0.7)):
            r = _FakeSpeciesRun(_dome_spec(), 1.0e-12, None, dose=dose)
            r.si_to_skin_ratio = ratio
            runs.append((H, r))
        a = dosimetry.assess_composition(runs, skin=True)
        self.assertAlmostEqual(a.si_to_skin_ratio, (0.9 + 3 * 0.7) / 4, places=12)
        self.assertIsNone(a.si_charged_to_skin_ratio)

    def test_combine_gives_si_its_own_error(self):
        # The Si error comes from the per-batch Si dose (skin x ratio), so a
        # detector that scatters while the skin is steady gets a real error bar.
        import statistics
        from lunarsim import jobs
        spec = _dome_spec()
        ratios = (0.70, 0.90, 0.80, 0.60)
        batches = [bridge.RunResult(spec=spec, tier=bridge.FULL_RUN, run_dir=Path("."),
                                    returncode=0, wall_seconds=1.0, dose_gy=1.0e-13,
                                    skin_dose_gy=1.0e-13, si_charged_to_skin_ratio=q)
                   for q in ratios]
        c = jobs._combine(spec, bridge.FULL_RUN, batches)
        self.assertEqual(c.skin_dose_rel_err, 0.0)
        expect = statistics.stdev(ratios) / 2.0 / statistics.fmean(ratios)
        self.assertAlmostEqual(c.si_charged_rel_err, expect, places=12)
        one = jobs._combine(spec, bridge.FULL_RUN, batches[:1])
        self.assertIsNone(one.si_charged_rel_err)

    def test_assess_composition_si_error_in_quadrature(self):
        H = dosimetry.GCR_COMPOSITION[0]
        runs = []
        for dose, ratio, err in ((1.0e-13, 0.9, 0.10), (3.0e-13, 0.7, 0.04)):
            r = _FakeSpeciesRun(_dome_spec(), 1.0e-12, None, dose=dose)
            r.si_charged_to_skin_ratio, r.si_charged_rel_err = ratio, err
            runs.append((H, r))
        a = dosimetry.assess_composition(runs, skin=True)
        w1, w2 = 1 * 0.9, 3 * 0.7          # relative Si charged rates (same flux)
        expect = ((w1 * 0.10) ** 2 + (w2 * 0.04) ** 2) ** 0.5 / (w1 + w2)
        self.assertAlmostEqual(a.si_charged_rel_err, expect, places=12)
        runs[1][1].si_charged_rel_err = None   # unknown for one species -> unknown
        self.assertIsNone(dosimetry.assess_composition(runs, skin=True).si_charged_rel_err)

    def test_neutral_scorers_ride_with_detector(self):
        spec = _dome_spec()
        self.assertNotIn("SiDoseNeutral", geometry.build_scorers(spec))
        os.environ[geometry.SI_DETECTOR_ENV] = "300"
        sc = geometry.build_scorers(spec)
        for name, chan in (("SiDoseNeutral", "Neutral"), ("SiDoseNeutron", "Neutron"),
                           ("SiDoseGamma", "Gamma")):
            self.assertIn(f's:Sc/{name}/Component  = "SiDetector"', sc)
            self.assertIn(f's:Sc/{name}/Channel    = "{chan}"', sc)

    def test_neutral_csvs_become_skin_ratios(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "skin_dose.csv").write_text("# h\n0, 4.0e-13\n")
            (run / "si_dose_neutral.csv").write_text("# h\n0, 0.8e-14\n")
            (run / "si_dose_neutron.csv").write_text("# h\n0, 0.6e-14\n")
            (run / "si_dose_gamma.csv").write_text("# h\n0, 0.2e-14\n")
            out = bridge.parse_results(run)
            bridge._pop_entry_channel_fractions(out)
            self.assertAlmostEqual(out["si_neutral_to_skin_ratio"], 0.02, places=12)
            self.assertAlmostEqual(out["si_neutron_to_skin_ratio"], 0.015, places=12)
            self.assertAlmostEqual(out["si_gamma_to_skin_ratio"], 0.005, places=12)
            import dataclasses
            from lunarsim import jobs
            keys = {"si_neutral_to_skin_ratio", "si_neutron_to_skin_ratio",
                    "si_gamma_to_skin_ratio"}
            for cls in (bridge.RunResult, jobs.ConvergedResult, dosimetry.DoseAssessment):
                fields = {f.name for f in dataclasses.fields(cls)}
                self.assertLessEqual(keys, fields, cls.__name__)
            for cls in (jobs.ConvergedResult, dosimetry.DoseAssessment):
                self.assertIn("si_neutral_rel_err", {f.name for f in dataclasses.fields(cls)})

    def test_combine_gives_si_neutral_its_own_error(self):
        import statistics
        from lunarsim import jobs
        spec = _dome_spec()
        ratios = (0.02, 0.03, 0.01, 0.02)
        batches = [bridge.RunResult(spec=spec, tier=bridge.FULL_RUN, run_dir=Path("."),
                                    returncode=0, wall_seconds=1.0, dose_gy=1.0e-13,
                                    skin_dose_gy=1.0e-13, si_neutral_to_skin_ratio=q)
                   for q in ratios]
        c = jobs._combine(spec, bridge.FULL_RUN, batches)
        self.assertAlmostEqual(c.si_neutral_to_skin_ratio, statistics.fmean(ratios), places=12)
        expect = statistics.stdev(ratios) / 2.0 / statistics.fmean(ratios)
        self.assertAlmostEqual(c.si_neutral_rel_err, expect, places=12)
        self.assertIsNone(c.si_charged_rel_err)          # no charged scorer -> no error

    def test_assess_composition_neutral_error_in_quadrature(self):
        H = dosimetry.GCR_COMPOSITION[0]
        runs = []
        for dose, ratio, err in ((1.0e-13, 0.02, 0.20), (3.0e-13, 0.01, 0.10)):
            r = _FakeSpeciesRun(_dome_spec(), 1.0e-12, None, dose=dose)
            r.si_neutral_to_skin_ratio, r.si_neutral_rel_err = ratio, err
            runs.append((H, r))
        a = dosimetry.assess_composition(runs, skin=True)
        w1, w2 = 1 * 0.02, 3 * 0.01
        self.assertAlmostEqual(a.si_neutral_to_skin_ratio, (w1 + w2) / 4, places=12)
        expect = ((w1 * 0.20) ** 2 + (w2 * 0.10) ** 2) ** 0.5 / (w1 + w2)
        self.assertAlmostEqual(a.si_neutral_rel_err, expect, places=12)
        runs[0][1].si_neutral_rel_err = None
        self.assertIsNone(dosimetry.assess_composition(runs, skin=True).si_neutral_rel_err)

    def test_q_and_let_scorers_ride_with_detector(self):
        spec = _dome_spec()
        sc = geometry.build_scorers(spec)
        self.assertNotIn("SiDoseEqCharged", sc)
        self.assertNotIn("SiLetCharged", sc)
        os.environ[geometry.SI_DETECTOR_ENV] = "300"
        sc = geometry.build_scorers(spec)
        self.assertIn('b:Sc/SiDoseEqCharged/WeightByQ  = "True"', sc)
        self.assertIn('s:Sc/SiDoseEqCharged/Channel    = "Charged"', sc)
        n = geometry.SI_LET_NBINS
        self.assertEqual(n, 10)
        self.assertEqual(sc.count('/Channel    = "Charged"'), 2 + n)
        # first bin open below, last open above, inner bins share edges
        self.assertNotIn("SiLetCharged00/LETMin", sc)
        self.assertIn("u:Sc/SiLetCharged00/LETMax     = 0.1\n", sc)
        self.assertIn("u:Sc/SiLetCharged01/LETMin     = 0.1\n", sc)
        self.assertIn("u:Sc/SiLetCharged04/LETMax     = 10\n", sc)
        self.assertIn("u:Sc/SiLetCharged05/LETMin     = 10\n", sc)
        self.assertIn(f"u:Sc/SiLetCharged{n - 1:02d}/LETMin     = 1000\n", sc)
        self.assertNotIn(f"SiLetCharged{n - 1:02d}/LETMax", sc)
        self.assertIn(f's:Sc/SiLetCharged{n - 1:02d}/OutputFile = "si_let_charged_{n - 1:02d}"', sc)

    def test_q_and_let_csvs_become_skin_ratios(self):
        n = geometry.SI_LET_NBINS
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "skin_dose.csv").write_text("# h\n0, 4.0e-13\n")
            (run / "si_doseeq_charged.csv").write_text("# h\n0, 1.2e-12\n")
            for k in range(n - 1):
                (run / f"si_let_charged_{k:02d}.csv").write_text("# h\n0, 4.0e-14\n")
            out = bridge.parse_results(run)
            bridge._pop_entry_channel_fractions(out)
            self.assertAlmostEqual(out["si_doseeq_charged_to_skin_ratio"], 3.0, places=12)
            self.assertIsNone(out["si_charged_let_ratios"])     # last bin missing
            self.assertNotIn("si_let_charged_gy", out)
            (run / f"si_let_charged_{n - 1:02d}.csv").write_text("# h\n0, 0\n")
            out = bridge.parse_results(run)
            bridge._pop_entry_channel_fractions(out)
            self.assertEqual(len(out["si_charged_let_ratios"]), n)
            self.assertAlmostEqual(out["si_charged_let_ratios"][0], 0.1, places=12)
            self.assertEqual(out["si_charged_let_ratios"][-1], 0.0)
            import dataclasses
            from lunarsim import jobs
            keys = {"si_doseeq_charged_to_skin_ratio", "si_charged_let_ratios"}
            for cls in (bridge.RunResult, jobs.ConvergedResult, dosimetry.DoseAssessment):
                self.assertLessEqual(keys, {f.name for f in dataclasses.fields(cls)},
                                     cls.__name__)

    def test_combine_averages_let_bins_and_errors_doseeq(self):
        import statistics
        from lunarsim import jobs
        spec = _dome_spec()
        hs = (3.0, 3.4, 2.6, 3.0)
        lets = ((0.1, 0.5), (0.3, 0.7), (0.2, 0.6), (0.2, 0.6))
        batches = [bridge.RunResult(spec=spec, tier=bridge.FULL_RUN, run_dir=Path("."),
                                    returncode=0, wall_seconds=1.0, dose_gy=1.0e-13,
                                    skin_dose_gy=1.0e-13, si_doseeq_charged_to_skin_ratio=h,
                                    si_charged_let_ratios=t)
                   for h, t in zip(hs, lets)]
        c = jobs._combine(spec, bridge.FULL_RUN, batches)
        self.assertAlmostEqual(c.si_doseeq_charged_to_skin_ratio, 3.0, places=12)
        self.assertAlmostEqual(c.si_doseeq_charged_rel_err,
                               statistics.stdev(hs) / 2.0 / 3.0, places=12)
        self.assertAlmostEqual(c.si_charged_let_ratios[0], 0.2, places=12)
        self.assertAlmostEqual(c.si_charged_let_ratios[1], 0.6, places=12)
        batches[2].si_charged_let_ratios = None        # one batch lacks the spectrum
        self.assertIsNone(jobs._combine(spec, bridge.FULL_RUN, batches).si_charged_let_ratios)

    def test_assess_composition_weights_doseeq_and_let(self):
        H = dosimetry.GCR_COMPOSITION[0]
        runs = []
        for dose, h, t, err in ((1.0e-13, 3.0, (0.2, 0.6), 0.1),
                                (3.0e-13, 2.0, (0.6, 0.2), 0.05)):
            r = _FakeSpeciesRun(_dome_spec(), 1.0e-12, None, dose=dose)
            r.si_doseeq_charged_to_skin_ratio, r.si_doseeq_charged_rel_err = h, err
            r.si_charged_let_ratios = t
            runs.append((H, r))
        a = dosimetry.assess_composition(runs, skin=True)
        self.assertAlmostEqual(a.si_doseeq_charged_to_skin_ratio, (3.0 + 3 * 2.0) / 4,
                               places=12)
        w1, w2 = 1 * 3.0, 3 * 2.0
        self.assertAlmostEqual(a.si_doseeq_charged_rel_err,
                               ((w1 * 0.1) ** 2 + (w2 * 0.05) ** 2) ** 0.5 / (w1 + w2),
                               places=12)
        self.assertAlmostEqual(a.si_charged_let_ratios[0], (0.2 + 3 * 0.6) / 4, places=12)
        self.assertAlmostEqual(a.si_charged_let_ratios[1], (0.6 + 3 * 0.2) / 4, places=12)
        runs[1][1].si_charged_let_ratios = None
        self.assertIsNone(dosimetry.assess_composition(runs, skin=True).si_charged_let_ratios)


class TestLndHarnessSiGate(unittest.TestCase):
    """lnd_absolute_recheck: the Si detector is the primary charged check, with
    its own error bar, and is on by default for [bare3m]."""

    @classmethod
    def setUpClass(cls):
        from paper import lnd_absolute_recheck as h
        cls.h = h

    def test_silicon_z_uses_detector_error(self):
        h = self.h
        row = {"si_charged_ugy_h": 0.87 * h.LND_CHARGED_UGY_H_SI,
               "si_charged_rel_err": 0.05, "rel_err": 0.014}
        ratio, sigma, z = h.charged_z(row, silicon=True)
        self.assertAlmostEqual(ratio, 0.87, places=12)
        self.assertAlmostEqual(sigma, 0.87 * (h.LND_CHARGED_REL_ERR ** 2 + 0.05 ** 2) ** 0.5,
                               places=12)
        row["si_charged_rel_err"] = None       # <2 batches: skin error borrowed
        _, sigma_b, _ = h.charged_z(row, silicon=True)
        self.assertAlmostEqual(sigma_b, 0.87 * (h.LND_CHARGED_REL_ERR ** 2 + 0.014 ** 2) ** 0.5,
                               places=12)

    def test_water_z_ignores_detector_error(self):
        h = self.h
        row = {"charged_tissue_ugy_h": h.LND_CHARGED_UGY_H_WATER,
               "si_charged_rel_err": 0.5, "rel_err": 0.02}
        ratio, sigma, z = h.charged_z(row)
        self.assertAlmostEqual(sigma, (h.LND_CHARGED_REL_ERR ** 2 + 0.02 ** 2) ** 0.5, places=12)
        self.assertEqual(z, 0.0)

    def test_detector_default_follows_bare3m(self):
        h = self.h
        self.assertEqual(h.resolve_si_detector(None, ["bare3m"]), h.SI_DETECTOR_DEFAULT_UM)
        self.assertEqual(h.resolve_si_detector(None, ["lnd", "jul22"]), 0.0)
        self.assertEqual(h.resolve_si_detector(0.0, ["bare3m"]), 0.0)
        self.assertEqual(h.resolve_si_detector(150.0, ["lnd"]), 150.0)

    def test_verdict_strings(self):
        h = self.h
        self.assertEqual(h._charged_verdict(-1.4), "CONSISTENT")
        self.assertTrue(h._charged_verdict(-2.3).startswith("LOW"))
        self.assertTrue(h._charged_verdict(2.3).startswith("HIGH"))

    def test_neutral_report_is_context_only(self):
        h = self.h
        self.assertIsNone(h.si_neutral_report({"si_charged_ugy_h": 8.9}))
        rep = h.si_neutral_report({"si_neutral_ugy_h": 0.20, "si_neutron_ugy_h": 0.12,
                                   "si_gamma_ugy_h": 0.05, "si_neutral_rel_err": 0.1})
        self.assertAlmostEqual(rep["other"], 0.03, places=12)
        self.assertAlmostEqual(rep["to_lnd"], 0.20 / h.LND_NEUTRAL_UGY_H_SI, places=12)
        self.assertAlmostEqual(rep["to_lnd_gross"], 0.20 / 4.7, places=12)
        self.assertAlmostEqual(rep["to_mb2024"], 0.20 / 0.0730, places=12)
        self.assertAlmostEqual(rep["neutron_share"], 0.6, places=12)
        self.assertAlmostEqual(rep["gamma_share"], 0.25, places=12)
        partial = h.si_neutral_report({"si_neutral_ugy_h": 0.20})
        self.assertIsNone(partial["other"])
        self.assertIsNone(partial["neutron_share"])

    def test_charged_q_report(self):
        h = self.h
        self.assertIsNone(h.si_charged_q_report({"si_charged_ugy_h": 8.9}))
        n = len(h.let_bin_edges())
        bins = [0.0] * n
        bins[2], bins[5], bins[n - 1] = 6.0, 2.0, 1.0      # [0.316,1), [10,31.6), [1000,inf)
        row = {"si_charged_ugy_h": 9.0, "si_doseeq_charged_usv_h": 36.0,
               "si_doseeq_charged_rel_err": 0.05, "si_let_charged_ugy_h": bins}
        rep = h.si_charged_q_report(row)
        self.assertAlmostEqual(rep["qbar"], 4.0, places=12)
        self.assertAlmostEqual(rep["q_z"], (4.0 - 4.3) / 0.7, places=12)
        ratio = 36.0 / (57.1 / 1.30)
        self.assertAlmostEqual(rep["h_ratio"], ratio, places=12)
        self.assertAlmostEqual(rep["h_sigma"],
                               ratio * ((10.6 / 57.1) ** 2 + 0.05 ** 2) ** 0.5, places=12)
        self.assertAlmostEqual(rep["let_closure"], 1.0, places=12)
        self.assertAlmostEqual(rep["high_let_fraction"], 3.0 / 9.0, places=12)
        self.assertEqual(h.let_bin_edges()[0][0], None)
        self.assertEqual(h.let_bin_edges()[-1][1], None)
        self.assertAlmostEqual(h.let_bin_edges()[5][0], 10.0, places=12)


class _FakeSpeciesRun:
    """Minimal ConvergedResult stand-in for the dosimetry dose-weighting path."""
    def __init__(self, spec, doseeq, frac, dose=1.0e-13, fout=1.0, relerr=0.05):
        self.spec = spec
        self.skin_dose_gy = self.dose_gy = dose
        self.fluence_outside = fout
        self.skin_dose_rel_err = self.dose_rel_err = relerr
        self.skin_doseeq_sv = self.skin_doseeq_nasa_sv = doseeq
        self.phantom_doseeq_sv = self.phantom_doseeq_nasa_sv = doseeq
        self.neutron_doseeq_fraction = frac


class TestEntryChannelSplit(unittest.TestCase):
    """LND-style absorbed split: per-species skin fractions combine weighted by
    each species' skin absorbed rate."""

    def _run(self, dose, neutral, neutron):
        r = _FakeSpeciesRun(_dome_spec(), 1.0e-12, None, dose=dose)
        r.neutral_dose_fraction, r.neutron_abs_fraction = neutral, neutron
        return r

    def test_absorbed_weighting(self):
        H = dosimetry.GCR_COMPOSITION[0]
        sr = [(H, self._run(1.0e-13, 0.6, 0.5)), (H, self._run(3.0e-13, 0.2, 0.1))]
        a = dosimetry.assess_composition(sr, skin=True)
        self.assertAlmostEqual(a.neutral_dose_fraction, (0.6 + 3 * 0.2) / 4, places=12)
        self.assertAlmostEqual(a.neutron_abs_fraction, (0.5 + 3 * 0.1) / 4, places=12)

    def test_missing_split_is_none(self):
        H = dosimetry.GCR_COMPOSITION[0]
        a = dosimetry.assess_composition([(H, _FakeSpeciesRun(_dome_spec(), 1.0e-12, 0.3))],
                                         skin=True)
        self.assertIsNone(a.neutral_dose_fraction)
        self.assertIsNone(a.neutron_abs_fraction)

    def test_assess_passes_split_through(self):
        a = dosimetry.assess(self._run(1.0e-13, 0.22, 0.18), phi_MV=400.0, skin=True)
        self.assertAlmostEqual(a.neutral_dose_fraction, 0.22, places=12)
        self.assertAlmostEqual(a.neutron_abs_fraction, 0.18, places=12)


class TestNeutronFraction(unittest.TestCase):
    """The secondary-neutron dose fraction: a ratio of two same-run dose-equivalents,
    combined across species dose-equivalent-weighted. Normalisation cancels, so these
    invariants hold without recomputing any flux/gauge factors."""

    def _two_species(self, fa, fb, ea=1.0e-12, eb=1.0e-12):
        spec = _dome_spec()
        H, Fe = dosimetry.GCR_COMPOSITION[0], dosimetry.GCR_COMPOSITION[4]
        return [(H, _FakeSpeciesRun(spec, ea, fa)),
                (Fe, _FakeSpeciesRun(spec, eb, fb))]

    def test_equal_fractions_combine_to_that_fraction(self):
        # If every species carries the same neutron fraction, the weighted mean is
        # it -- independent of the (very different) H/Fe dose-eq weights.
        a = dosimetry.assess_composition(self._two_species(0.4, 0.4), skin=True)
        self.assertAlmostEqual(a.neutron_fraction, 0.4, places=12)

    def test_single_species_passes_fraction_through(self):
        spec = _dome_spec()
        sr = [(dosimetry.GCR_COMPOSITION[0], _FakeSpeciesRun(spec, 1.0e-12, 0.31))]
        a = dosimetry.assess_composition(sr, skin=True)
        self.assertAlmostEqual(a.neutron_fraction, 0.31, places=12)

    def test_species_missing_fraction_drops_out(self):
        # A species with no neutron scorer (frac=None) leaves both numerator and
        # denominator, so the combined value is the remaining species' fraction.
        a = dosimetry.assess_composition(self._two_species(0.5, None), skin=True)
        self.assertAlmostEqual(a.neutron_fraction, 0.5, places=12)

    def test_none_everywhere_yields_none(self):
        a = dosimetry.assess_composition(self._two_species(None, None), skin=True)
        self.assertIsNone(a.neutron_fraction)

    def test_dose_eq_weighting_favours_the_heavier_contributor(self):
        # Identical species (same flux) so the weight is purely the dose-equivalent:
        # entry B carries 10x A's H, so the combined fraction sits near B's 0.2, far
        # below the 0.5 midpoint of a plain average.
        spec = _dome_spec()
        H = dosimetry.GCR_COMPOSITION[0]
        sr = [(H, _FakeSpeciesRun(spec, 1.0e-13, 0.8)),
              (H, _FakeSpeciesRun(spec, 1.0e-12, 0.2))]
        a = dosimetry.assess_composition(sr, skin=True)
        expected = (0.8 * 1.0e-13 + 0.2 * 1.0e-12) / (1.0e-13 + 1.0e-12)
        self.assertAlmostEqual(a.neutron_fraction, expected, places=12)
        self.assertLess(a.neutron_fraction, 0.5)

    def test_assess_passes_neutron_fraction_through(self):
        spec = _dome_spec()
        r = _FakeSpeciesRun(spec, 1.0e-12, 0.27)
        a = dosimetry.assess(r, phi_MV=400.0, skin=True)
        self.assertAlmostEqual(a.neutron_fraction, 0.27, places=12)


class _FakeRun:
    """Minimal RunResult stand-in: the kernel fold reads only `.spec`."""
    def __init__(self, spec):
        self.spec = spec


class TestSpeKernelFold(unittest.TestCase):
    """The acute SPE dose now comes from folding the event spectrum against the
    shielded proton response kernel, not a rare-tail-starved direct MC. Pins the
    wiring and the validated behind-shield numbers so a silent edit can't regress
    them (physics validation of the kernel itself lives in the offline build)."""

    # the exact shielded 7.5 m dome the kernel R(E) was calibrated on
    def _cal_dome(self):
        return HabitatSpec(name="d", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("polyethylene", 10.0),
                                  WallLayer("aluminium", 5.0),
                                  WallLayer("regolith", 70.0)])

    def test_worst_case_reproduces_validated_behind_shield_dose(self):
        from lunarsim import dosimetry
        from lunarsim.bridge import WORST_CASE_SPE
        a = dosimetry.assess_spe(_FakeRun(self._cal_dome()), WORST_CASE_SPE,
                                 skin=False)
        self.assertEqual(a.method, "kernel-fold")
        self.assertTrue(a.calibrated)
        self.assertFalse(a.material_indicative)   # 94% Al-equivalent column
        self.assertEqual(a.sky_fraction, 0.5)
        self.assertEqual(a.spectrum, "k2021")
        # feb1956 behind 147.5 g/cm^2, depth kernel, sky 0.5, shipped K2021 spectrum
        # (2026-11-29; legacy King gave BFO N 10.82, skin N 22.47 mSv). 2026-12-02
        # fold-then-interpolate in depth (147.5 is between the 100/150 grid depths):
        # 17.35 -> 17.55, skin 33.90 -> 34.44 (per-node blend read low). 2026-12-08:
        # BFO = RBE 1.5 x absorbed of the 3-6 cm shell in mGy-Eq (was the 6-11 cm
        # NASA-Q H 17.55 mSv; the old quantity stays as deep_msv)
        self.assertAlmostEqual(a.event_msv, 11.14, delta=0.2)   # headline = BFO mGy-Eq
        self.assertAlmostEqual(a.deep_msv, 17.55, delta=0.3)
        self.assertAlmostEqual(a.skin_msv, 34.44, delta=0.5)
        self.assertGreater(a.skin_msv, a.event_msv)           # skin > BFO (depth)
        self.assertLess(a.fraction_of("nasa_30day"), 0.1)     # far under the limit

    def test_hard_event_dominates_behind_shield(self):
        # the shielding-dependent fork: the HARD event (feb1956) doses the crew more
        # behind thick regolith than the SOFT high-fluence one (aug1972), despite
        # aug1972's ~13x larger total fluence (K2021) -- soft protons are stopped.
        from lunarsim import dosimetry
        from lunarsim.bridge import WORST_CASE_SPE, SOFT_SPE
        r = _FakeRun(self._cal_dome())
        hard = dosimetry.assess_spe(r, WORST_CASE_SPE, skin=False)
        soft = dosimetry.assess_spe(r, SOFT_SPE, skin=False)
        self.assertGreater(hard.event_msv, 3 * soft.event_msv)

    def test_thin_wall_is_assessed_thick_wall_is_not(self):
        # the depth kernel spans 0-200 g/cm^2: a thin wall is now a measurement
        # (the old one-wall kernel withheld it); beyond 200 no verdict is issued.
        from lunarsim import dosimetry
        from lunarsim.bridge import WORST_CASE_SPE
        thin = HabitatSpec(name="t", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("aluminium", 5.0)])   # ~13.5 g/cm^2
        a = dosimetry.assess_spe(_FakeRun(thin), WORST_CASE_SPE, skin=False)
        self.assertTrue(a.calibrated)
        self.assertEqual(a.validity_note, "")
        thick = HabitatSpec(name="k", shape="dome", inner_radius_cm=750.0,
                            walls=[WallLayer("aluminium", 100.0)])  # ~270 g/cm^2
        b = dosimetry.assess_spe(_FakeRun(thick), WORST_CASE_SPE, skin=False)
        self.assertFalse(b.calibrated)
        self.assertEqual(b.verdict(), "NOT ASSESSED")
        self.assertIn("200 g/cm²", b.validity_note)


class TestGcrThinWallFold(unittest.TestCase):
    """Below the ~19 g/cm^2 crossover the flood normalisation over-counts wall-bred
    secondaries (a 7.5 mm Al dome reads a nonphysical ~3500 mSv/yr under flood), so
    the chronic-GCR headline is served instead by the phantom-matched kernel fold.
    Pins the wiring and the regime gate. NOTE: the thin-wall *total* is deliberately
    not pinned -- on the corrected H/He/C/Si/Fe kernel it is heavy-ion dominated and
    carries the documented thin-slab Bragg-limited over-read (the kernel's clean
    regime is thick shielding / the flood engine). The trustworthy, regression-
    guarded thin quantity is the light-ion (H+He+C) partial. Physics validation of
    the kernel lives offline.

    The pinned numbers are folds of the legacy 5-ion LUMPED kernel, so setUp pins
    model 'none' explicitly. These tests used to pass only when an earlier module
    leaked 'none' into the env; run alone they got the shipped per-element default
    (light-ion partial 97 vs 196) and failed."""

    def setUp(self):
        self._saved_env = os.environ.get("LUNARSIM_GCR_PERELEMENT")
        dosimetry.set_perelement_model("none")

    def tearDown(self):
        _restore_perelement_model(self._saved_env)

    def _thin_dome(self):
        # 7.5 mm aluminium dome ~ 2.03 g/cm^2 -- the thinnest kernel anchor
        return HabitatSpec(name="d", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("aluminium", 0.75)])

    @staticmethod
    def _light_ion_partial_msv(a):
        """H+He+C contribution to the thin-wall fold, in mSv/yr. This is the part
        of the thin-wall number that is physically trustworthy -- see the class-
        level note on the heavy-ion over-read."""
        yr = dosimetry.SECONDS_PER_DAY * dosimetry.DAYS_PER_YEAR * 1e3
        return sum(c["doseeq_rate_sv_s"] for c in a.contributions
                   if c.get("species") in ("H", "He", "C")) * yr

    def test_thin_al_dome_light_ion_partial(self):
        # The thin-wall TOTAL is NOT pinned here on purpose. Since the Al kernel was
        # regenerated onto the corrected H/He/C/Si/Fe composition (b0a1ab6, 2026-09-14:
        # Si (Z=14) replaced O for the Z=10-20 group, Fe regridded 3->6 nodes), the
        # thin-anchor total is heavy-ion dominated (~85% Si+Fe at 2.025 g/cm^2) and
        # reads ~1280 mSv/yr -- the documented thin-slab Bragg-limited heavy-ion
        # over-read (memory: thin-shield-bragg-limit, crossover-discontinuity). The
        # kernel's clean regime is THICK shielding (flood engine, >=19 g/cm^2); the
        # trustworthy thin quantity is the light-ion (H+He+C) partial, which is what
        # this test pins. The old 342.6 / 295.4 totals predate the Si+6-node-Fe
        # kernel and no longer describe it.
        from lunarsim import dosimetry
        spec = self._thin_dome()
        self.assertTrue(dosimetry._gcr_thinwall_applies(spec))
        self.assertTrue(dosimetry._gcr_thinwall_calibrated(spec))
        a = dosimetry.assess_gcr_thinwall(spec, mission_days=365.0, phi_MV=400.0)
        self.assertEqual(a.regime, "thinwall")
        self.assertIsNone(a.neutron_fraction)      # no neutron twin in this kernel
        # offline fold, light-ion partial at the thinnest (2.025 g/cm^2) anchor
        self.assertAlmostEqual(self._light_ion_partial_msv(a), 196.4, delta=1.0)

    def test_per_species_effective_dose_sums_to_headline(self):
        from lunarsim import dosimetry
        a = dosimetry.assess_gcr_thinwall(self._thin_dome(), phi_MV=400.0)
        yr = dosimetry.SECONDS_PER_DAY * dosimetry.DAYS_PER_YEAR * 1e3
        esum = sum(c["doseeq_rate_sv_s"] for c in a.contributions) * yr
        self.assertAlmostEqual(esum, a.annual_msv, delta=0.5)

    def test_dose_decreases_with_wall_thickness(self):
        from lunarsim import dosimetry
        def E(tcm):
            s = HabitatSpec(name="t", shape="dome", inner_radius_cm=750.0,
                            walls=[WallLayer("aluminium", tcm)])
            return dosimetry.assess_gcr_thinwall(s, phi_MV=400.0).annual_msv
        # monotone falling across the thin band (0.75 -> ~3.7 -> ~7 cm Al)
        self.assertGreater(E(0.75), E(3.7))
        self.assertGreater(E(3.7), E(7.0))

    def test_near_gate_light_ion_partial_is_stable(self):
        # The kernel and flood engines do NOT meet continuously at the ~19 g/cm^2
        # crossover: the kernel total steps well above the flood-validated ~130
        # mSv/yr (it reads ~540 at 18.9 g/cm^2, heavy-ion dominated). That step is a
        # documented finding, not an invariant to pin (memory: crossover-
        # discontinuity -- the earlier "engines meet at ~130" assumption was
        # disproven). What IS stable approaching the gate is the light-ion (H+He+C)
        # partial, which stays ~190 mSv/yr across the thin band; this test pins that
        # and records the gate discontinuity so a silent edit can't hide it.
        from lunarsim import dosimetry
        s = HabitatSpec(name="g", shape="dome", inner_radius_cm=750.0,
                        walls=[WallLayer("aluminium", 7.0)])   # ~18.9 g/cm^2
        a = dosimetry.assess_gcr_thinwall(s, phi_MV=400.0)
        self.assertAlmostEqual(self._light_ion_partial_msv(a), 191.2, delta=1.0)
        # the kernel total sits well above the flood ~130 at the gate (discontinuity)
        self.assertGreater(a.annual_msv, 300.0)

    def test_thick_design_stays_on_flood_path(self):
        from lunarsim import dosimetry
        thick = HabitatSpec(name="std", shape="dome", inner_radius_cm=750.0,
                            walls=[WallLayer("polyethylene", 10.0),
                                   WallLayer("regolith", 70.0)])   # ~134 g/cm^2
        self.assertFalse(dosimetry._gcr_thinwall_applies(thick))

    def test_non_kernel_thin_wall_is_flagged_indicative(self):
        # A material with no shipped thin-wall kernel of its own must fold on the
        # aluminium kernel and be flagged indicative. Titanium is used because it
        # has no material-specific kernel (and is not a hydrogen-moderation wall, so
        # it never will) -- unlike polyethylene/EVA, which now ship their own.
        from lunarsim import dosimetry
        if dosimetry._has_gcr_kernel("titanium"):
            self.skipTest("titanium kernel unexpectedly present")
        ti = HabitatSpec(name="ti", shape="dome", inner_radius_cm=750.0,
                         walls=[WallLayer("titanium", 0.5)])   # ~2.26 g/cm^2, thin
        self.assertTrue(dosimetry._gcr_thinwall_applies(ti))
        self.assertEqual(dosimetry._gcr_calibration_material(ti), "aluminium")
        self.assertFalse(dosimetry._gcr_thinwall_calibrated(ti))  # not Al-dominated

    def test_eva_suit_folds_against_its_own_kernel_when_shipped(self):
        """An EVA suit design must dispatch to the suit-calibrated kernel (not the
        aluminium one) and report a calibrated thin-wall dose. Skips until the EVA
        kernel JSON is present on this machine (the harness generates it offline)."""
        from lunarsim import dosimetry
        from lunarsim.spec import eva_suit_spec
        if not dosimetry._has_gcr_kernel("evasuit"):
            self.skipTest("EVA kernel not shipped on this machine yet")
        spec = eva_suit_spec()
        legacy = dataclasses.replace(dosimetry.current_model(), perelement="none")
        with dosimetry.use_model(legacy):            # material kernels = 5-ion path
            self.assertEqual(dosimetry._gcr_calibration_material(spec), "evasuit")
            self.assertTrue(dosimetry._gcr_thinwall_applies(spec))   # ~0.28 g/cm^2
            self.assertTrue(dosimetry._gcr_thinwall_calibrated(spec))  # suit-family wall
            a = dosimetry.assess_gcr_thinwall(spec, mission_days=365.0, phi_MV=400.0)
        self.assertEqual(a.regime, "thinwall")
        self.assertGreater(a.annual_msv, 0.0)
        # per-species effective dose must sum to the headline (same invariant as Al)
        yr = dosimetry.SECONDS_PER_DAY * dosimetry.DAYS_PER_YEAR * 1e3
        esum = sum(c["doseeq_rate_sv_s"] for c in a.contributions) * yr
        self.assertAlmostEqual(esum, a.annual_msv, delta=0.5)

    def test_eva_suit_falls_back_to_aluminium_without_kernel(self):
        """Before the EVA kernel is shipped, a suit design still folds (against the Al
        kernel) but is flagged indicative -- the tool must never crash on a missing
        material kernel."""
        from lunarsim import dosimetry
        from lunarsim.spec import eva_suit_spec
        spec = eva_suit_spec()
        if dosimetry._has_gcr_kernel("evasuit"):
            self.skipTest("EVA kernel present; fallback path not exercised")
        self.assertEqual(dosimetry._gcr_calibration_material(spec), "aluminium")
        self.assertFalse(dosimetry._gcr_thinwall_calibrated(spec))   # suit != aluminium
        a = dosimetry.assess_gcr_thinwall(spec, phi_MV=400.0)
        self.assertIsNotNone(a)

    def test_polyethylene_folds_against_its_own_kernel_when_shipped(self):
        """A polyethylene-walled design must dispatch to the poly-calibrated kernel
        (not the aluminium one) and report a calibrated thin-wall dose. Skips until
        the poly kernel JSON is present (the harness generates it offline)."""
        from lunarsim import dosimetry
        if not dosimetry._has_gcr_kernel("polyethylene"):
            self.skipTest("polyethylene kernel not shipped on this machine yet")
        # Sit exactly on the 2.025 g/cm^2 anchor (like the Al _thin_dome): the
        # sum-to-headline invariant below is only exact at an anchor, because the
        # log-log inter-anchor interpolation does not commute with the organ sum.
        spec = HabitatSpec(name="poly", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("polyethylene", 2.025 / 0.94)])  # = 2.025 g/cm^2
        legacy = dataclasses.replace(dosimetry.current_model(), perelement="none")
        with dosimetry.use_model(legacy):            # material kernels = 5-ion path
            self.assertEqual(dosimetry._gcr_calibration_material(spec), "polyethylene")
            self.assertTrue(dosimetry._gcr_thinwall_applies(spec))
            self.assertTrue(dosimetry._gcr_thinwall_calibrated(spec))  # poly-dominated wall
            a = dosimetry.assess_gcr_thinwall(spec, mission_days=365.0, phi_MV=400.0)
        self.assertEqual(a.regime, "thinwall")
        self.assertGreater(a.annual_msv, 0.0)
        # per-species effective dose must sum to the headline (same invariant as Al)
        yr = dosimetry.SECONDS_PER_DAY * dosimetry.DAYS_PER_YEAR * 1e3
        esum = sum(c["doseeq_rate_sv_s"] for c in a.contributions) * yr
        self.assertAlmostEqual(esum, a.annual_msv, delta=0.5)

    def test_polyethylene_falls_back_to_aluminium_without_kernel(self):
        """Before the poly kernel is shipped, a polyethylene design still folds
        (against the Al kernel) but is flagged indicative -- the tool must never
        crash on a missing material kernel."""
        from lunarsim import dosimetry
        spec = HabitatSpec(name="poly", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("polyethylene", 5.0)])
        if dosimetry._has_gcr_kernel("polyethylene"):
            self.skipTest("polyethylene kernel present; fallback path not exercised")
        self.assertEqual(dosimetry._gcr_calibration_material(spec), "aluminium")
        self.assertFalse(dosimetry._gcr_thinwall_calibrated(spec))   # poly != aluminium
        a = dosimetry.assess_gcr_thinwall(spec, phi_MV=400.0)
        self.assertIsNotNone(a)

    def test_perelement_kernel_flags_non_aluminium_walls_indicative(self):
        """Without its own per-element kernel a polyethylene or suit wall folds on Al
        transport and must NOT be reported as material-calibrated (review
        2026-11-15). An aluminium wall stays calibrated. Each material check skips
        once that material's per-element kernel is installed (see
        test_perelem_material for the installed path)."""
        from lunarsim import dosimetry
        from lunarsim.spec import eva_suit_spec
        if not dosimetry._has_perelem_kernel():
            self.skipTest("per-element kernel not present")
        pe = dataclasses.replace(dosimetry.current_model(), perelement="perelement")
        poly = HabitatSpec(name="poly", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("polyethylene", 2.025 / 0.94)])
        al = HabitatSpec(name="al", shape="dome", inner_radius_cm=750.0,
                         walls=[WallLayer("aluminium", 2.025 / 2.7)])
        with dosimetry.use_model(pe):
            if not dosimetry._has_perelem_material_kernel("polyethylene"):
                self.assertEqual(dosimetry._gcr_fold_material(poly), "aluminium")
                self.assertFalse(dosimetry._gcr_thinwall_calibrated(poly))
            if not dosimetry._has_perelem_material_kernel("evasuit"):
                self.assertFalse(dosimetry._gcr_thinwall_calibrated(eva_suit_spec()))
            self.assertTrue(dosimetry._gcr_thinwall_calibrated(al))

    def test_eva_kernel_is_shell_corrected_composition(self):
        """Regression guard: the shipped EVA kernel must stay on the shell wall
        geometry and the corrected H/He/C/Si/Fe composition -- never slip back to
        the original flat_slab / O / 3-node-Fe build, which carried both the
        deep-slope over-attenuation and the Fe under-nodalization (~31% of the Fe
        fluence folded) that were fixed for the aluminium kernel. Skips until the
        EVA kernel is shipped on this machine."""
        from lunarsim import dosimetry
        if not dosimetry._has_gcr_kernel("evasuit"):
            self.skipTest("EVA kernel not shipped on this machine yet")
        K = dosimetry._load_gcr_thinwall_kernel("evasuit")
        self.assertEqual(K["meta"].get("wall_geometry"), "shell")
        self.assertEqual(K["meta"].get("composition"), "corrected")
        species = K["points"][0]["species"]          # species set is grid-invariant
        self.assertIn("Si", species)                 # Z=10-20 representative, not O
        self.assertNotIn("O", species)
        self.assertEqual(len(species["Fe"]["nodes_pernuc_mev"]), 6)  # regridded, not 3


class _FakeComposition:
    """A run_composition stand-in result: carries just enough for the worker's
    post-run handling (`ok`, the rel-err fields) and the display fold (`spec`)."""
    def __init__(self, spec):
        self.spec = spec
        self.ok = True
        self.dose_rel_err = 0.05
        self.skin_dose_rel_err = 0.05


class TestCombinedThinWallRender(unittest.TestCase):
    """The _poll callback must serve the thin-wall Gate 1 fold for a COMBINED
    ('SPE+GCR') job below the crossover too -- the combined branch returns before
    the pure-GCR thin-wall gate, so a 7.5 mm Al dome was rendering the nonphysical
    ~3500 mSv/yr flood number under NASA Q. Drives the real callback."""

    class _FakeResult:
        """Spec-only fold stand-in that also carries the report statistics the
        combined branch stamps into the markdown."""
        def __init__(self, spec):
            self.spec = spec
            self.ok = True
            self.n_batches, self.total_primaries, self.wall_seconds = 12, 24000, 100.0

    def _job(self, spec):
        from lunarsim.jobs import JobStatus
        from lunarsim.bridge import WORST_CASE_SPE, FULL_RUN
        return types.SimpleNamespace(
            spec=spec, result=self._FakeResult(spec), spe=WORST_CASE_SPE,
            tier=FULL_RUN,
            combined=True, status=JobStatus.DONE, progress=1.0, rel_err=0.1,
            progress_cap=12, max_batches=12, batches_done=12, elapsed=100.0)

    def _poll_with(self, spec):
        from lunarsim import gui
        job = self._job(spec)
        orig_get = gui.default_runner.get
        gui.default_runner.get = lambda jid: job
        try:
            return gui._poll(1, None, None, "fake")
        finally:
            gui.default_runner.get = orig_get

    def test_combined_thin_al_dome_serves_thinwall_gate1(self):
        spec = HabitatSpec(name="d", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("aluminium", 0.75)])   # ~2.03 g/cm^2
        _bar, _st, _metrics, _an, _dis, report, overlay = self._poll_with(spec)
        # Gate 1 overlay is the folded ICRP effective dose, NOT the flood artifact
        # (275.0 since the 2026-12-14 regolith-floor promotion, x1.116 measured lift;
        # 246.4 on the per-element kernel + Matthiae-absolute flux since the
        # 2026-11-05 20 GeV/n tail promotion; 227.6 pre-tail, = the
        # accuracy_vs_depth kernel column @2.03; was 295.4 under the lumped
        # rigidity kernel, 342.6 before that -- see the anchor test above)
        self.assertAlmostEqual(overlay["phantom"], 275.0, delta=1.0)
        self.assertIsNone(overlay["skin"])       # E belongs to the body, not the wall
        self.assertLess(overlay["phantom"], 400.0)          # not the ~3500 flood number
        self.assertIn("thin-wall", report)               # regime is labelled
        self.assertIn("ICRP-60 Q(L)", report)            # folded on ICRP Q, not NASA
        self.assertIn("Gate 2", report)                  # SPE gate still present

    def test_report_carries_confidence_band(self):
        """The downloadable report labels the GCR headline with the advisory
        confidence band. A 2 g/cm^2 dome is the thin-wall kernel regime.
        (The band is report-only; it is deliberately NOT shown on the GUI.)"""
        spec = HabitatSpec(name="d", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("aluminium", 0.75)])   # ~2.03 g/cm^2
        _bar, _st, _metrics, _an, _dis, report, _ov = self._poll_with(spec)
        self.assertIn("Confidence: MEDIUM (thin-wall kernel)", report)

    def test_report_and_card_carry_systematic_band(self):
        """The report carries the model-spread band and the provenance stamp; the
        score card no longer shows the band line (removed 2026-11-27)."""
        spec = HabitatSpec(name="d", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("aluminium", 0.75)])   # ~2.03 g/cm^2
        _bar, _st, metrics, _an, _dis, report, _ov = self._poll_with(spec)
        self.assertIn("Systematic band: systematic", report)
        self.assertIn("20 GeV/n ceiling", report)
        self.assertIn("Provenance: `git=", report)
        self.assertIn("engine=kernel", report)
        self.assertNotIn("MC statistics only", str(metrics))


class TestCombinedJobOrchestration(unittest.TestCase):
    """A combined ('SPE+GCR') job must transport exactly ONE MC -- the GCR
    composition. The acute-SPE gate is a response-kernel fold with no MC of its
    own, so the SPE MC must never be launched (it was rare-tail-starved and could
    veto a GCR result it never fed). Guards the jobs.py orchestration, which the
    pure-fold tests above cannot reach."""

    def _wait_terminal(self, runner, jid, timeout=5.0):
        import time
        from lunarsim.jobs import JobStatus
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = runner.get(jid)
            if job.status in (JobStatus.DONE, JobStatus.ERROR, JobStatus.CANCELLED):
                return job
            time.sleep(0.01)
        self.fail("combined job did not reach a terminal state in time")

    def test_combined_runs_gcr_mc_only_no_spe_mc(self):
        from lunarsim import jobs
        from lunarsim.jobs import LocalThreadRunner, JobStatus
        from lunarsim.bridge import WORST_CASE_SPE

        calls = {"composition": 0, "converged": 0}

        def fake_composition(spec, tier, **kw):
            calls["composition"] += 1
            return _FakeComposition(spec)

        def fake_converged(spec, tier, **kw):
            calls["converged"] += 1        # must never fire in a combined job
            return _FakeComposition(spec)

        orig_comp, orig_conv = jobs.run_composition, jobs.run_converged
        jobs.run_composition, jobs.run_converged = fake_composition, fake_converged
        try:
            runner = LocalThreadRunner(max_parallel=1)
            jid = runner.submit(self._cal_dome(), spe=WORST_CASE_SPE, combined=True)
            job = self._wait_terminal(runner, jid)
        finally:
            jobs.run_composition, jobs.run_converged = orig_comp, orig_conv

        self.assertEqual(job.status, JobStatus.DONE)
        self.assertEqual(calls["composition"], 1)   # the one GCR MC
        self.assertEqual(calls["converged"], 0)      # NO acute-SPE MC
        self.assertEqual(job.phase, "gcr")           # only the GCR phase runs
        self.assertIsNotNone(job.spe)                # SPE gate still folded at display
        # the field that carried the removed SPE run is gone
        self.assertNotIn("spe_result", job.__dataclass_fields__)

    # reuse the calibrated 7.5 m dome from the fold tests
    _cal_dome = TestSpeKernelFold._cal_dome


class TestSafeName(unittest.TestCase):
    """spec.safe_name must yield a path/param-file-safe token no matter what the
    (possibly imported) design name contains, so an odd name can never crash a
    run or corrupt run.txt. See bridge.py mkdtemp / vis-dir / header sites."""

    def _named(self, name):
        return HabitatSpec(name=name, shape="dome", inner_radius_cm=300.0,
                           walls=[WallLayer("aluminium", 5.0)])

    def test_plain_name_survives(self):
        self.assertEqual(self._named("dome_A").safe_name, "dome_A")

    def test_slash_and_space_and_punctuation_are_neutralised(self):
        sn = self._named("Bob's Dome/v2").safe_name
        self.assertRegex(sn, r"^[A-Za-z0-9._-]+$")
        self.assertNotIn("/", sn)
        self.assertNotIn(" ", sn)

    def test_newline_cannot_break_the_param_file(self):
        # a newline in the name would inject a live line into run.txt's header
        sn = self._named("evil\nSc/Foo/Quantity = Bad").safe_name
        self.assertNotIn("\n", sn)
        self.assertRegex(sn, r"^[A-Za-z0-9._-]+$")

    def test_empty_or_symbol_only_falls_back(self):
        self.assertEqual(self._named("").safe_name, "habitat")
        self.assertEqual(self._named("///").safe_name, "habitat")

    def test_length_is_capped(self):
        self.assertLessEqual(len(self._named("x" * 200).safe_name), 48)


class TestArealDensityConfidence(unittest.TestCase):
    """The advisory trust band that flags designs sitting on the crossover cliff.
    Advisory only -- it must never be mistaken for a computed dose."""

    def test_thick_wall_is_high_confidence(self):
        self.assertEqual(dosimetry.areal_density_confidence(54.0)["level"], "high")

    def test_thin_wall_is_medium_and_mentions_floor_albedo(self):
        # 2026-12-14 floor lift: the kernel is no longer optimistic (~1.0x
        # OLTARIS at 10 g/cm2), so the band must not call it that any more.
        band = dosimetry.areal_density_confidence(8.0)
        self.assertEqual(band["level"], "medium")
        self.assertNotIn("optimistic", band["message"].lower())
        self.assertIn("albedo", band["message"].lower())

    def test_gate_band_reports_small_step(self):
        msg = dosimetry.areal_density_confidence(19.0)["message"]
        self.assertNotIn("1.2x", msg)
        self.assertIn("9%", msg)

    def test_gate_band_is_low_confidence(self):
        for ad in (13.0, 19.0, 25.0, 39.0):
            self.assertEqual(dosimetry.areal_density_confidence(ad)["level"],
                             "low", f"ad={ad} should be low-confidence")

    def test_every_band_carries_a_message(self):
        for ad in (5.0, 19.0, 60.0):
            b = dosimetry.areal_density_confidence(ad)
            self.assertTrue(b["label"] and b["message"])


class TestRegolithSweep(unittest.TestCase):
    """Thick-regolith dose-vs-depth sweep harness (regolith_sweep.py): the
    geometry/normalisation invariants a silent edit could break without ever
    running TOPAS. Physics validation (the actual curve vs Akisheva) is a PC/MC
    job, not asserted here."""

    def setUp(self):
        from lunarsim import regolith_sweep as rs
        self.rs = rs

    def test_areal_density_hand_values(self):
        # REDMoon column: 22 cm @1.76, 49 cm @2.11, rest @1.78 (below surface).
        cases = {0.0: 0.0, 0.30: 22 * 1.76 + 8 * 2.11,
                 0.50: 22 * 1.76 + 28 * 2.11,
                 1.00: 22 * 1.76 + 49 * 2.11 + 29 * 1.78,
                 3.00: 22 * 1.76 + 49 * 2.11 + 229 * 1.78}
        for depth_m, expect in cases.items():
            _, areal = self.rs.column_for_depth(depth_m * 100)
            self.assertAlmostEqual(areal, expect, places=3, msg=f"depth={depth_m}")

    def test_areal_density_monotonic(self):
        areals = [self.rs.column_for_depth(d * 100)[1] for d in self.rs.DEPTHS_M]
        self.assertEqual(areals, sorted(areals))

    def test_bare_reference_has_no_slab(self):
        slabs, areal = self.rs.column_for_depth(0.0)
        self.assertEqual(slabs, [])
        self.assertEqual(areal, 0.0)

    def test_surface_layer_sits_on_top_deep_layer_against_phantom(self):
        # 3 m: densest packing order is surface(1.76) highest z, deep(1.78) lowest.
        slabs, _ = self.rs.column_for_depth(300.0)
        # slab tuples: (material, density, hlz, centre_z); sort by centre_z.
        by_z = sorted(slabs, key=lambda s: s[3])
        self.assertEqual(by_z[0][0], "LunarReg178")   # deepest, against phantom
        self.assertEqual(by_z[-1][0], "LunarReg176")  # surface, top of column
        # bottom face of the lowest slab sits on the phantom north pole (RMIN).
        low = by_z[0]
        self.assertAlmostEqual(low[3] - low[2], self.rs.config.WALL_RMIN_CM, places=3)

    def test_phi_ff_scales_with_primaries_and_matches_kernel(self):
        # phi_ff = rings*az*hist/(pi*spot^2); independent of stand-off / slab size.
        base = self.rs.config.PHI_FF_CM2  # kernel at 4 hist
        self.assertAlmostEqual(self.rs.phi_ff_cm2(self.rs.config.HISTORIES), base,
                               places=6)
        self.assertAlmostEqual(self.rs.phi_ff_cm2(8) / self.rs.phi_ff_cm2(4), 2.0,
                               places=6)

    def test_grazing_ray_stays_inside_slab(self):
        # thickest slab: grazing ring must enter the top face within SLAB_HL.
        theta = max(t for _, t in self.rs.templates._ring_directions())
        z_top = self.rs.config.WALL_RMIN_CM + 300.0
        reach = z_top * math.tan(math.radians(theta))
        self.assertLess(reach + self.rs.BEAM_SPOT_CM, self.rs.SLAB_HL_CM)

    def test_param_file_emits_species_ceiling_and_scorers(self):
        fe = next(s for s in dosimetry.GCR_COMPOSITION if s[0] == "Fe")
        txt = self.rs.build_param_file(3.0, fe, histories=8, seed=1)
        self.assertIn('BeamParticle = "GenericIon(26,56)"', txt)  # full string, no crash
        self.assertIn("549.7 g/cm^2", txt)   # 22@1.76 + 49@2.11 + 229@1.78
        # 100 GeV/n ceiling -> top TOTAL energy = 1e5 * A.
        self.assertIn(f"{self.rs.EMAX_PER_NUC_MEV * 56:g} MeV", txt)
        for organ in ("skin", "core"):
            self.assertIn(f'Sc/Shell_{organ}_I/Quantity   = "DoseEquivalent_ICRP"', txt)
            self.assertIn(f'Sc/Shell_{organ}_D/Quantity   = "DoseToMedium"', txt)
        self.assertIn(f'Ph/Default/Type = "{self.rs.config.PHYSICS}"', txt)

    def test_generate_then_collect_roundtrips_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self.rs.generate(out, histories=4, seeds=1, threads=0)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["phi_MV"], self.rs.PHI_MV)
            self.assertEqual(len(manifest["runs"]),
                             len(self.rs.DEPTHS_M) * len(dosimetry.GCR_COMPOSITION))
            self.assertTrue((out / "run.sh").exists())
            # No CSVs yet -> collect must mark every point incomplete, not crash.
            res = self.rs.collect(out)
            self.assertTrue(all(not r["usable"] for r in res["rows"]))


class TestFloodPerelementIsolation(unittest.TestCase):
    """The 'perelement' per-element GCR model is a 10-single-element THIN-kernel
    composition. The flood (deep) engine transports the 5 representative ions, so it
    must run the coherent 5-ion 'matthia2013' group model instead: fold_gcr_thinwall
    sets LUNARSIM_GCR_PERELEMENT=perelement as a process-global env to drive the
    10-ion thin kernel, and under that env the raw C/Si/Fe integrals are their
    SINGLE-ELEMENT Matthiae spectra -- wrong under the 5-ion band abundances the
    flood carries. These tests pin the guard (dosimetry.flood_baseline_model /
    jobs.run_composition's wrapper) that maps the flood to matthia2013. Before
    2026-10-27 it mapped to the legacy 'none' baseline (memory
    flood-heavy-abundance-overweight). No TOPAS."""

    def setUp(self):
        self._saved_env = os.environ.get("LUNARSIM_GCR_PERELEMENT")
        # capture the 5-ion matthia2013 group integrals the flood must read
        dosimetry.set_perelement_model("matthia2013")
        self.base_C = dosimetry._gcr_integral(6, 12, 400.0)
        self.base_Si = dosimetry._gcr_integral(14, 28, 400.0)
        self.base_Fe = dosimetry._gcr_integral(26, 56, 400.0)
        self.base_comp = dosimetry.active_composition(400.0)
        dosimetry.set_perelement_model("perelement")
        self.elem_C = dosimetry._gcr_integral(6, 12, 400.0)

    def tearDown(self):
        _restore_perelement_model(self._saved_env)

    def test_flood_model_mapping(self):
        # perelement maps to the coherent 5-ion Matthiae model for the flood;
        # matthia2013 and the explicit legacy none are left untouched.
        self.assertEqual(dosimetry.flood_model_for("none"), "none")
        self.assertEqual(dosimetry.flood_model_for("matthia2013"), "matthia2013")
        self.assertEqual(dosimetry.flood_model_for("perelement"), "matthia2013")

    def test_sanity_leak_exists_without_guard(self):
        # Document the bug the guard defends against: raw under perelement the C
        # integral is the single-element carbon spectrum's band, NOT the Z=3-9 group.
        # (Both normalise to the proton full range, so the full-range totals agree;
        # the difference is the per-element spectral SHAPE, visible in a sub-range.)
        dosimetry.set_perelement_model("perelement")
        elem = dosimetry._gcr_integral(6, 12, 400.0, 10.0, 300.0)
        dosimetry.set_perelement_model("matthia2013")
        grp = dosimetry._gcr_integral(6, 12, 400.0, 10.0, 300.0)
        self.assertNotAlmostEqual(elem, grp, places=4)

    def test_flood_baseline_model_maps_perelement_to_matthia(self):
        dosimetry.set_perelement_model("perelement")
        with dosimetry.flood_baseline_model():
            # scoped model, not a process-global env write
            self.assertEqual(dosimetry.current_model().perelement, "matthia2013")
            self.assertEqual(os.environ.get("LUNARSIM_GCR_PERELEMENT"), "perelement")
            self.assertAlmostEqual(dosimetry._gcr_integral(6, 12, 400.0), self.base_C, places=6)
            self.assertAlmostEqual(dosimetry._gcr_integral(14, 28, 400.0), self.base_Si, places=6)
            self.assertAlmostEqual(dosimetry._gcr_integral(26, 56, 400.0), self.base_Fe, places=6)
            self.assertEqual(dosimetry.active_composition(400.0), self.base_comp)
        # restored for the thin kernel after the block
        self.assertEqual(dosimetry.current_model().perelement, "perelement")
        self.assertAlmostEqual(dosimetry._gcr_integral(6, 12, 400.0), self.elem_C, places=6)

    def test_flood_baseline_model_noop_for_matthia(self):
        # matthia2013 is a coherent abundance+spectrum pair: the guard must NOT
        # disturb it (flood under matthia2013 stays matthia2013).
        dosimetry.set_perelement_model("matthia2013")
        inside = outside = None
        with dosimetry.flood_baseline_model():
            self.assertEqual(dosimetry.current_model().perelement, "matthia2013")
            inside = dosimetry._gcr_integral(6, 12, 400.0)
        outside = dosimetry._gcr_integral(6, 12, 400.0)
        self.assertAlmostEqual(inside, outside, places=9)

    def test_assess_composition_uses_matthia_flux_under_perelement(self):
        # End-to-end through the real flood assessment: under the perelement env the
        # per-species flux must be abundance * the matthia2013 GROUP integral, on the
        # flood (energy) LIS form whatever form the caller's env carries.
        spec = _cyl_spec()
        crow = next(r for r in self.base_comp if r[2] == 6)   # the carbon row
        _n, _p, z, a, ab, _g = crow
        fake = types.SimpleNamespace(
            dose_gy=1.0e-12, skin_dose_gy=1.0e-12, fluence_outside=1.0e-3,
            dose_rel_err=0.01, skin_dose_rel_err=0.01,
            neutron_doseeq_fraction=None, spec=spec)
        dosimetry.set_perelement_model("perelement")
        flood = dosimetry.current_model().flood()
        with dosimetry.use_model(flood):
            base_C = dosimetry._gcr_integral(6, 12, 400.0)
        res = dosimetry.assess_composition([(crow, fake)], phi_MV=400.0, skin=False)
        self.assertIsNotNone(res)
        c = next(x for x in res.contributions if x["species"] == crow[0])
        self.assertAlmostEqual(c["flux_cm2_s"], ab * base_C, places=9)
        self.assertEqual(res.provenance["lis_form"], dosimetry.FLOOD_LIS_FORM)
        self.assertEqual(res.provenance["perelement"], "matthia2013")
        # the assessment must restore the thin-kernel env on the way out
        self.assertEqual(os.environ.get("LUNARSIM_GCR_PERELEMENT"), "perelement")


class TestMatthiaAbsoluteNormalisation(unittest.TestCase):
    """Under the Matthiae models the GCR flux keeps the model's own ABSOLUTE
    normalisation (PAMELA Dec-2009 validated) -- the calibration is only the 2*pi sr
    hemisphere. The legacy proton-clone 'none' model keeps the 2.0 /cm^2/s pin.
    Checks fluxes only, never a dose (target-blind). No TOPAS."""

    def setUp(self):
        self._saved_env = os.environ.get("LUNARSIM_GCR_PERELEMENT")
        self._saved_lis = os.environ.get("LUNARSIM_GCR_LIS")

    def tearDown(self):
        _restore_perelement_model(self._saved_env)
        if self._saved_lis is None:
            os.environ.pop("LUNARSIM_GCR_LIS", None)
            dosimetry._load_make_source.cache_clear()
            dosimetry._calibration_factor.cache_clear()
        else:
            dosimetry.set_lis_form(self._saved_lis)

    def test_legacy_none_keeps_pin(self):
        dosimetry.set_perelement_model("none")
        for form in (dosimetry.FLOOD_LIS_FORM, dosimetry.KERNEL_LIS_FORM):
            dosimetry.set_lis_form(form)
            self.assertAlmostEqual(dosimetry._gcr_integral(1, 1, 400.0),
                                   dosimetry.GCR_PROTON_FLUX_REF_2PI, places=9)

    def test_matthia_models_use_hemisphere_only(self):
        ms = dosimetry._load_make_source()
        for model in ("matthia2013", "perelement"):
            dosimetry.set_perelement_model(model)
            for form in (dosimetry.FLOOD_LIS_FORM, dosimetry.KERNEL_LIS_FORM):
                dosimetry.set_lis_form(form)
                ms = dosimetry._load_make_source()
                self.assertEqual(dosimetry._calibration_factor(),
                                 dosimetry.UPPER_HEMISPHERE_SR)
                W = ms.matthia_W_for_phi(400.0)
                absolute = 2.0 * math.pi * ms._mattia_group_integral(
                    1, W, 10.0, ms.GCR_EMAX_PER_NUC, 4000)
                self.assertAlmostEqual(dosimetry._gcr_integral(1, 1, 400.0),
                                       absolute, places=6)

    def test_matthia_absolute_exceeds_legacy_pin(self):
        # Matthiae absolute 2pi proton flux at solar min is ~2.4-2.5 /cm^2/s,
        # i.e. the legacy 2.0 pin under-reads the measured spectrum by ~20%.
        dosimetry.set_perelement_model("matthia2013")
        dosimetry.set_lis_form(dosimetry.FLOOD_LIS_FORM)
        f = dosimetry._gcr_integral(1, 1, 400.0)
        self.assertTrue(2.3 < f < 2.6, f)

    def test_modulation_still_lowers_flux(self):
        dosimetry.set_perelement_model("matthia2013")
        dosimetry.set_lis_form(dosimetry.FLOOD_LIS_FORM)
        lo, hi = dosimetry._gcr_integral(1, 1, 400.0), dosimetry._gcr_integral(1, 1, 1100.0)
        self.assertLess(hi, lo)


class TestGcrModelScoping(unittest.TestCase):
    """The GCR model is an explicit immutable value scoped per thread, so a
    thin-kernel fold cannot leak its rigidity/perelement settings into a later
    flood assessment or make_source subprocess. Provenance stamps round-trip.
    No TOPAS."""

    def setUp(self):
        self._saved_env = os.environ.get("LUNARSIM_GCR_PERELEMENT")
        self._saved_lis = os.environ.get("LUNARSIM_GCR_LIS")

    def tearDown(self):
        _restore_perelement_model(self._saved_env)
        if self._saved_lis is None:
            os.environ.pop("LUNARSIM_GCR_LIS", None)
        else:
            os.environ["LUNARSIM_GCR_LIS"] = self._saved_lis

    def test_env_round_trip(self):
        m = dosimetry.GcrModel(lis_form="energy", perelement="matthia2013",
                               emax_per_nuc=5.0e3, shape="pernuc")
        self.assertEqual(dosimetry.GcrModel.from_env(m.env()), m)

    def test_flood_model(self):
        m = dosimetry.GcrModel(lis_form="rigidity", perelement="perelement")
        f = m.flood()
        self.assertEqual(f.lis_form, dosimetry.FLOOD_LIS_FORM)
        self.assertEqual(f.perelement, "matthia2013")

    def test_fold_does_not_leak(self):
        os.environ["LUNARSIM_GCR_LIS"] = dosimetry.FLOOD_LIS_FORM
        before_env = dict(os.environ)
        before = dosimetry.current_model()
        dosimetry.fold_gcr_thinwall(_cyl_spec(), phi_MV=400.0)
        self.assertEqual(dosimetry.current_model(), before)
        self.assertEqual(dict(os.environ), before_env)

    def test_use_model_is_thread_local(self):
        import threading
        outer = dosimetry.current_model()
        seen = {}
        inner = dosimetry.GcrModel(lis_form="energy", perelement="none")

        def worker():
            seen["worker"] = dosimetry.current_model()

        with dosimetry.use_model(inner):
            self.assertEqual(dosimetry.current_model(), inner)
            t = threading.Thread(target=worker)
            t.start()
            t.join()
        self.assertEqual(seen["worker"], outer)
        self.assertEqual(dosimetry.current_model(), outer)

    def test_generate_source_passes_model_env(self):
        from lunarsim import bridge
        calls = []

        def fake_run(cmd, **kw):
            calls.append(kw.get("env"))
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        m = dosimetry.GcrModel(lis_form="energy", perelement="matthia2013")
        with mock.patch("subprocess.run", side_effect=fake_run), \
                dosimetry.use_model(m), tempfile.TemporaryDirectory() as td:
            try:
                bridge.generate_source(Path(td), bridge.QUICK_LOOK)
            except Exception:
                pass            # only the subprocess env matters here
        self.assertTrue(calls)
        for env in calls:
            self.assertEqual(env["LUNARSIM_GCR_LIS"], "energy")
            self.assertEqual(env["LUNARSIM_GCR_PERELEMENT"], "matthia2013")

    def test_provenance_round_trip_and_mismatch(self):
        m = dosimetry.GcrModel(lis_form="energy", perelement="matthia2013")
        text = dosimetry.provenance_str(dosimetry.provenance(m, engine="flood"))
        parsed = dosimetry.parse_provenance(text)
        self.assertEqual(parsed["lis_form"], "energy")
        self.assertEqual(parsed["engine"], "flood")
        self.assertEqual(dosimetry.provenance_mismatch(text, m), [])
        other = dosimetry.GcrModel(lis_form="rigidity", perelement="matthia2013")
        self.assertTrue(any(w.startswith("lis_form=")
                            for w in dosimetry.provenance_mismatch(text, other)))
        self.assertEqual(dosimetry.provenance_mismatch("", m), ["unstamped"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
