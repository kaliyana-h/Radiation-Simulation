"""Regression guard for the regolith-site composition feature (Development #1).

HabitatSpec.regolith_site selects which lunar terrain surrounds the habitat --
"mare" (Apollo-17 high-Ti basalt, the DEFAULT and every shipped anchor) or
"highland" (Apollo-16 feldspathic). It is a COMPOSITION-ONLY choice: the REDMoon
density profile is identical between sites, so habitat mass and areal density do
not move, and leaving the field unset must reproduce the mare default exactly.

Four things must not silently regress:
  * the generator (paper/regolith_composition.py) produces a normalised 8-element
    vector for each site, with the highland/mare heavy-element contrast intact;
  * the spec round-trips the field and defaults to mare, and rejects bad sites;
  * bridge writes the correct Ge/RegolithMat/Layer* selectors per site, BEFORE
    the environment include, and the buried berm/overburden follow the site;
  * a site swap leaves areal density / shell mass invariant (mass-neutral), so no
    existing anchor can move.

TARGET-BLIND: no dose value, limit, or external reference appears here.

    cd ~/topas && python3 -m unittest lunarsim.tests.test_regolith_site -v
"""
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lunarsim.spec import (HabitatSpec, WallLayer, REGOLITH_SITES, MATERIALS,
                           regolith_layer_materials, wall_topas_material)
from lunarsim.bridge import build_parameter_file, QUICK_LOOK
from paper import regolith_composition as rc


# --------------------------------------------------------------------------
# Composition generator
# --------------------------------------------------------------------------
class TestCompositionGenerator(unittest.TestCase):

    def test_both_sites_normalise_to_one(self):
        for site in ("mare", "highland"):
            fr = rc.element_fractions(rc.ASSAYS[site])
            self.assertAlmostEqual(sum(fr.values()), 1.0, places=9)
            self.assertEqual(set(fr), set(rc._M))  # exactly the 8 elements

    def test_highland_is_a_weaker_heavy_producer(self):
        # The whole physics point: highland strips out the Ti+Fe that drive the
        # mare fast-neutron / HZE-fragment field.
        m = rc.element_fractions(rc.ASSAYS["mare"])
        h = rc.element_fractions(rc.ASSAYS["highland"])
        self.assertLess(h["Ti"] + h["Fe"], 0.25 * (m["Ti"] + m["Fe"]))
        self.assertGreater(h["Al"], 2.0 * m["Al"])

    def test_shipped_blocks_match_generator(self):
        # lunar_environment.txt must carry exactly what the generator emits for
        # both sites (mare = Lunar Sourcebook Table 7.15 col 17a, highland =
        # col 16), so the shipped materials stay reproducible from the source.
        import pathlib
        env = (pathlib.Path(__file__).resolve().parents[2]
               / "lunar_environment.txt").read_text()
        for site in ("mare", "highland"):
            for line in rc.topas_blocks(site).splitlines():
                if "/Fractions" in line:
                    self.assertIn(line, env)

    def test_emit_blocks_cover_three_densities(self):
        blocks = rc.topas_blocks("highland")
        for name in ("LunarHigh176", "LunarHigh211", "LunarHigh178"):
            self.assertIn(f"Ma/{name}/Fractions", blocks)


# --------------------------------------------------------------------------
# Spec field: round-trip, default, validation
# --------------------------------------------------------------------------
class TestSpecField(unittest.TestCase):

    def test_default_is_mare(self):
        self.assertEqual(HabitatSpec().regolith_site, "mare")

    def test_round_trip_preserves_site(self):
        for site in REGOLITH_SITES:
            s = HabitatSpec(regolith_site=site)
            self.assertEqual(HabitatSpec.from_json(s.to_json()).regolith_site, site)

    def test_legacy_design_without_field_loads_as_mare(self):
        # A design saved before this feature has no regolith_site key.
        legacy = {"name": "old", "shape": "dome", "inner_radius_cm": 400.0,
                  "walls": [{"material": "aluminium", "thickness_cm": 5.0}]}
        self.assertEqual(HabitatSpec.from_dict(legacy).regolith_site, "mare")

    def test_bad_site_rejected(self):
        with self.assertRaises(ValueError):
            HabitatSpec(regolith_site="mars").validate()


# --------------------------------------------------------------------------
# Bridge: per-site selectors, ordering, buried berm, mass-neutrality
# --------------------------------------------------------------------------
class TestBridgeWiring(unittest.TestCase):

    def _run_file(self, site, shape="buried"):
        spec = HabitatSpec(name="t", shape=shape, inner_radius_cm=300.0,
                           burial_depth_cm=100.0,
                           walls=[WallLayer("aluminium", 5.0)],
                           regolith_site=site)
        return spec, build_parameter_file(spec, QUICK_LOOK,
                                          "gcr_source.txt", "lunar_environment.txt")

    def test_layer_materials_match_site(self):
        # The three surface layers get their Material assigned DIRECTLY (TOPAS 3.9
        # does not resolve a string param whose RHS is another string param name).
        for site in REGOLITH_SITES:
            _, txt = self._run_file(site)
            l1, l2, l3 = regolith_layer_materials(site)
            self.assertIn(f's:Ge/RegolithL1/Material = "{l1}"', txt)
            self.assertIn(f's:Ge/RegolithL2/Material = "{l2}"', txt)
            self.assertIn(f's:Ge/RegolithL3/Material = "{l3}"', txt)

    def test_layer_materials_precede_environment_include(self):
        # The run file's assignment must be the SOLE definition, so it has to
        # precede the include (which defines the layers but leaves Material unset).
        _, txt = self._run_file("highland")
        self.assertLess(txt.index("s:Ge/RegolithL1/Material"),
                        txt.index("includeFile = lunar_environment.txt"))

    def test_buried_berm_follows_site(self):
        _, txt = self._run_file("highland")
        self.assertIn('s:Ge/SideBerm/Material     = "LunarHigh178"', txt)
        self.assertIn('s:Ge/Overburden/Material     = "LunarHigh178"', txt)

    def test_site_swap_is_mass_neutral(self):
        # Composition-only: a mare<->highland swap must not move areal density or
        # shell mass for any shape, so no shielding anchor can shift.
        for shape in ("dome", "cylinder", "quonset", "buried"):
            mare = HabitatSpec(shape=shape, inner_radius_cm=300.0,
                               walls=[WallLayer("aluminium", 5.0)],
                               regolith_site="mare")
            high = mare.copy(regolith_site="highland")
            self.assertAlmostEqual(mare.areal_density_gcm2(),
                                   high.areal_density_gcm2(), places=9)
            self.assertAlmostEqual(mare.shell_mass_kg(),
                                   high.shell_mass_kg(), places=9)


# --------------------------------------------------------------------------
# Wall material "regolith" follows the site (in-situ ISRU construction)
# --------------------------------------------------------------------------
class TestRegolithWallFollowsSite(unittest.TestCase):

    def test_helper_regolith_follows_site(self):
        # An engineered regolith wall is built from the LOCAL soil.
        self.assertEqual(wall_topas_material("regolith", "mare"), "LunarReg178")
        self.assertEqual(wall_topas_material("regolith", "highland"), "LunarHigh178")

    def test_helper_other_materials_are_site_invariant(self):
        # Only "regolith" tracks the site; every other wall material is fixed.
        for mat in ("aluminium", "polyethylene", "water", "concrete", "titanium"):
            for site in REGOLITH_SITES:
                self.assertEqual(wall_topas_material(mat, site),
                                 MATERIALS[mat]["topas"])

    def test_regolith_wall_emits_site_material(self):
        # A habitat whose outer wall is engineered regolith must build that wall
        # from the SELECTED terrain, not a fixed mare block.
        for site, expect in (("mare", "LunarReg178"), ("highland", "LunarHigh178")):
            spec = HabitatSpec(name="t", shape="dome", inner_radius_cm=250.0,
                               walls=[WallLayer("aluminium", 20.0),
                                      WallLayer("regolith", 30.0)],
                               regolith_site=site)
            txt = build_parameter_file(spec, QUICK_LOOK,
                                       "gcr_source.txt", "lunar_environment.txt")
            self.assertIn(f's:Ge/Wall1/Material     = "{expect}"', txt)

    def test_regolith_wall_swap_is_mass_neutral(self):
        # Same mass-neutral guarantee as the terrain swap, now with the regolith
        # as an engineered WALL layer: composition changes, density does not.
        for shape in ("dome", "cylinder", "quonset", "buried"):
            mare = HabitatSpec(shape=shape, inner_radius_cm=300.0,
                               walls=[WallLayer("regolith", 30.0)],
                               regolith_site="mare")
            high = mare.copy(regolith_site="highland")
            self.assertAlmostEqual(mare.areal_density_gcm2(),
                                   high.areal_density_gcm2(), places=9)
            self.assertAlmostEqual(mare.shell_mass_kg(),
                                   high.shell_mass_kg(), places=9)


# --------------------------------------------------------------------------
# Layer geometry (shared by every site -- only the material changes)
# --------------------------------------------------------------------------
class TestRegolithLayerEdges(unittest.TestCase):
    """The REDMoon profile (Dobynde & Guo 2021) in lunar_environment.txt: 1.76
    g/cm3 to 22 cm, a 49 cm THICK 2.11 band to 71 cm, 1.78 to 300 cm. Guards the
    2026-10-28 fix (the band used to stop at 49 cm, ~7 g/cm2 short) and that the
    three boxes stay contiguous and gap-free."""

    def _boxes(self):
        import re
        txt = (_REPO_ROOT / "lunar_environment.txt").read_text()
        out = {}
        for n in (1, 2, 3):
            hlz = float(re.search(rf"d:Ge/RegolithL{n}/HLZ\s*=\s*([-\d.]+) cm", txt).group(1))
            tz = float(re.search(rf"d:Ge/RegolithL{n}/TransZ\s*=\s*([-\d.]+) cm", txt).group(1))
            out[n] = (-(tz + hlz), -(tz - hlz))    # (top depth, bottom depth) cm
        return out

    def test_layer_edges(self):
        b = self._boxes()
        for n, (top, bot) in {1: (0.0, 22.0), 2: (22.0, 71.0), 3: (71.0, 300.0)}.items():
            self.assertAlmostEqual(b[n][0], top, places=6, msg=f"L{n} top")
            self.assertAlmostEqual(b[n][1], bot, places=6, msg=f"L{n} bottom")

    def test_burial_sweep_profile_matches_environment(self):
        from lunarsim import regolith_sweep as rs
        b = self._boxes()
        for (_, _, top, bot), n in zip(rs.REGOLITH_LAYERS, (1, 2, 3)):
            self.assertAlmostEqual(top, b[n][0], places=6)
            if n < 3:                               # sweep's last layer is open-ended
                self.assertAlmostEqual(bot, b[n][1], places=6)


if __name__ == "__main__":
    unittest.main()
