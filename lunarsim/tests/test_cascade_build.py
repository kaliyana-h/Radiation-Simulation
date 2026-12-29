"""Headless cascade run file (trajviz.build_cascade_run) is TOPAS-complete.

Regression: the cascade builder missed the per-run Ge/RegolithL*/Material
assignment added with the regolith-site knob, so TOPAS stopped with
"Unable to find Parameter name: Ge/RegolithL1/Material". Text-only check, no TOPAS."""
import math
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from lunarsim import trajviz
from lunarsim.spec import (HabitatSpec, REGOLITH_SITES, WallLayer, eva_suit_spec,
                           regolith_layer_materials)
from lunarsim.tests.test_pipeline import _dome_spec


def _params(run_txt: Path) -> str:
    return run_txt.read_text() + "\n" + (run_txt.parent / "lunar_environment.txt").read_text()


def _no_comments(text: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


class CascadeRunFile(unittest.TestCase):
    def _build(self, spec):
        d = tempfile.mkdtemp()
        return trajviz.build_cascade_run(spec, d, n_histories=5)

    def test_every_component_has_a_material(self):
        for spec in (_dome_spec(), replace(_dome_spec(), burial_depth_cm=0.0)):
            text = _no_comments(_params(self._build(spec)))
            comps = set(re.findall(r"s:Ge/(\w+)/Type\s*=\s*\"(?!Group\")", text))
            mats = set(re.findall(r"s:Ge/(\w+)/Material\s*=", text))
            self.assertTrue({"RegolithL1", "RegolithL2", "RegolithL3"} <= comps)
            self.assertEqual(comps - mats, set(), spec)

    def test_site_materials_assigned_before_include(self):
        for site in REGOLITH_SITES:
            run = self._build(replace(_dome_spec(), regolith_site=site))
            text = run.read_text()
            inc = text.index("includeFile = lunar_environment.txt")
            for i, m in enumerate(regolith_layer_materials(site), 1):
                line = f's:Ge/RegolithL{i}/Material = "{m}"'
                self.assertEqual(text.count(line), 1, (site, line))
                self.assertLess(text.index(line), inc)



class CascadeShellsClearSolids(unittest.TestCase):
    """No vacuum tracking shell may touch another component: TOPAS aborts on any
    overlap. Regression: the EVA suit's 20 cm shell cut its 20-22 cm air gauge."""

    @staticmethod
    def _extents(text):
        """{component: (nearest, farthest) distance from the origin, cm} for every
        sphere and cylinder in the run file."""
        num = lambda name, key: float((re.search(
            rf"d:Ge/{name}/{key}\s*=\s*([-\d.]+)", text) or [0, 0])[1])
        out = {}
        for name, kind in re.findall(r's:Ge/(\w+)/Type\s*=\s*"(TsSphere|TsCylinder)"', text):
            r0, r1 = num(name, "RMin"), num(name, "RMax")
            if kind == "TsSphere":
                c = abs(num(name, "TransZ"))
                out[name] = (max(c - r1, 0.0), c + r1) if c else (r0, r1)
                continue
            # axial centre: Z upright, Y for the quonset (rotated about X)
            c = abs(num(name, "TransY" if num(name, "RotX") else "TransZ"))
            hl = num(name, "HL")
            out[name] = (math.hypot(r0, max(c - hl, 0.0)), math.hypot(r1, c + hl))
        return out

    def _check(self, spec, **kw):
        run = trajviz.build_cascade_run(spec, tempfile.mkdtemp(), n_histories=5, **kw)
        ext = self._extents(_no_comments(run.read_text()))
        shells = {n for n in ext if re.fullmatch(r"T\d+", n)}
        self.assertGreaterEqual(len(shells), 4)       # at least one inside
        radii = trajviz._tracking_radii(spec)
        self.assertEqual(radii, sorted(radii))
        self.assertLess(max(radii), trajviz._cascade_beam(spec)[0])
        self.assertIn("InnerShell", ext)
        self.assertIn("Phantom", ext)
        hits = [(t, n) for t in sorted(shells) for n in ext if n != t
                and ext[t][0] < ext[n][1] and ext[n][0] < ext[t][1]
                # a cylinder's floor lies below z = 0, its inner shells above
                and not (n.startswith("Floor") and ext[t][1] < spec.inner_radius_cm)]
        self.assertEqual(hits, [], (spec.shape, spec.inner_radius_cm, spec.height_cm, kw,
                                    {k: ext[k] for h in hits for k in h}))

    def test_eva_suit(self):
        self._check(eva_suit_spec())

    def test_gui_size_range(self):
        for shape in ("dome", "cylinder", "quonset", "buried"):
            for inner in (150.0, 200.0, 300.0, 435.0, 600.0, 800.0):
                for height in ((None,) if shape == "dome" else (None, 200.0, 600.0, 1200.0)):
                    for wall in (0.75, 20.0):
                        with self.subTest(shape=shape, inner=inner, height=height, wall=wall):
                            self._check(HabitatSpec(
                                name="s", shape=shape, inner_radius_cm=inner, height_cm=height,
                                walls=[WallLayer("aluminium", wall)]))

    def test_orbit(self):
        for shape in ("dome", "cylinder"):
            for inner in (150.0, 220.0, 435.0):
                with self.subTest(shape=shape, inner=inner):
                    self._check(HabitatSpec(name="o", shape=shape, inner_radius_cm=inner,
                                            walls=[WallLayer("aluminium", 2.0)]), orbit=True)


class CascadeSkySource(unittest.TestCase):
    """The cascade fires the dose runs' inward hemisphere sky, not a TOPAS
    Isotropic source (which emits outward from the centre of its component)."""

    def _text(self, spec=None, **kw):
        d = tempfile.mkdtemp()
        return _no_comments(trajviz.build_cascade_run(spec or _dome_spec(), d, **kw).read_text())

    def test_uses_gcr_block_beams(self):
        text = self._text(n_histories=80)
        self.assertNotIn("Isotropic", text)
        self.assertNotIn("SkySource", text)
        srcs = re.findall(r's:So/(GCR\d+)/Type\s*=\s*"Beam"', text)
        self.assertEqual(len(srcs), 40)
        hist = [int(n) for n in re.findall(r"i:So/GCR\d+/NumberOfHistoriesInRun\s*=\s*(\d+)", text)]
        self.assertEqual(len(hist), 40)
        self.assertTrue(70 <= sum(hist) <= 90, sum(hist))
        self.assertIn('s:So/GCR0/BeamParticle = "proton"', text)

    def test_beam_starts_outside_tracking_shells_and_inside_world(self):
        spec = _dome_spec()
        text = self._text(spec)
        br = float(re.search(r"d:Ge/BeamRadius\s*=\s*([\d.]+)", text).group(1))
        world = float(re.search(r"d:Ge/World/HLX\s*=\s*([\d.]+)", text).group(1))
        self.assertGreater(br, max(trajviz._tracking_radii(spec)))
        self.assertGreater(br, 990.0)               # regolith slab corners
        self.assertGreater(world, br)

    def test_horizon_masks_low_rings(self):
        zen = lambda t: max(float(z) for z in re.findall(r"d:Ge/GAim\d+/RotY\s*=\s*([\d.]+)", t))
        self.assertGreater(zen(self._text()), 60.0)
        self.assertLessEqual(zen(self._text(horizon_deg=30)), 60.0)

    def test_regolith_layers_scored(self):
        text = self._text()
        for i in (1, 2, 3):
            self.assertIn(f's:Sc/G{i}/Surface = "RegolithL{i}/AnySurface"', text)

    def test_figure_shows_ground(self):
        d = Path(tempfile.mkdtemp())
        fig = trajviz.build_figure(d, spec=_dome_spec())
        lo, hi = fig.layout.scene.zaxis.range
        self.assertLess(lo, 0)
        self.assertTrue(any(t.name == "regolith layers" for t in fig.data))

    def test_figure_fits_orbit_cylinder(self):
        # 2026-12-16: a 2 m x 6 m orbit module was drawn as a 2 m sphere in a
        # +-2.3 m box; the view must now hold the whole closed cylinder
        spec = replace(_dome_spec(), shape="cylinder", inner_radius_cm=200.0,
                       height_cm=600.0)
        d = Path(tempfile.mkdtemp())
        fig = trajviz.build_figure(d, spec=spec, orbit=True)
        lo, hi = fig.layout.scene.zaxis.range
        wall = spec.total_wall_cm
        self.assertLess(lo, -wall)
        self.assertGreater(hi, 600.0 + wall)
        self.assertGreater(fig.layout.scene.xaxis.range[1], spec.outer_radius_cm)
        self.assertFalse(any(t.name == "regolith layers" for t in fig.data))
        meshes = [t for t in fig.data if t.type == "mesh3d"]
        self.assertEqual(len(meshes), len(spec.walls))
        self.assertAlmostEqual(max(meshes[-1].z), 600.0 + wall, places=3)
        self.assertAlmostEqual(min(meshes[-1].z), -wall, places=3)

    def test_figure_dome_view_unchanged(self):
        spec = _dome_spec()
        fig = trajviz.build_figure(Path(tempfile.mkdtemp()), spec=spec)
        self.assertAlmostEqual(fig.layout.scene.xaxis.range[1],
                               1.15 * spec.outer_radius_cm, places=6)
        self.assertAlmostEqual(fig.layout.scene.zaxis.range[1],
                               1.15 * spec.outer_radius_cm, places=6)

    def test_figure_true_proportions(self):
        # 2026-12-29: aspectmode="data" sized the box from the tracks, which run
        # metres outside it, and drew the EVA suit as a squat drum
        from lunarsim import gui
        from lunarsim.spec import eva_suit_spec
        for spec in (eva_suit_spec(), _dome_spec()):
            fig = trajviz.build_figure(Path(tempfile.mkdtemp()), spec=spec)
            sc = gui._style_cascade(fig).layout.scene
            self.assertEqual(sc.aspectmode, "manual")
            cm = [(ax.range[1] - ax.range[0]) / r for ax, r in
                  ((sc.xaxis, sc.aspectratio.x), (sc.yaxis, sc.aspectratio.y),
                   (sc.zaxis, sc.aspectratio.z))]
            self.assertAlmostEqual(cm[0], cm[1], places=6)
            self.assertAlmostEqual(cm[0], cm[2], places=6)

    def test_slender_suit_rays_are_aimed(self):
        from lunarsim.spec import eva_suit_spec
        spec = eva_suit_spec()
        n = trajviz.cascade_histories(spec)
        text = self._text(spec, n_histories=n)
        self.assertEqual(text.count('"WeightedDiscBeam"'), 40)
        z = float(re.search(r"BiasTargetZ\s*=\s*([\d.]+)", text).group(1))
        rb = float(re.search(r"BiasRadius\s*=\s*([\d.]+)", text).group(1))
        top = spec.effective_height_cm + spec.total_wall_cm
        self.assertAlmostEqual(z, top / 2, places=2)
        # the aimed circle covers the whole suit from every direction, not more
        self.assertAlmostEqual(rb, (z ** 2 + spec.outer_radius_cm ** 2) ** 0.5, places=2)

    def test_habitats_keep_the_even_sky(self):
        for shape in ("dome", "cylinder", "quonset", "buried"):
            spec = replace(_dome_spec(), shape=shape)
            self.assertIsNone(trajviz._cascade_aim(spec), shape)
            self.assertEqual(trajviz.cascade_histories(spec), 100)
            self.assertNotIn("WeightedDiscBeam", self._text(spec))

    def test_suit_note_says_rays_are_aimed(self):
        from lunarsim import gui
        self.assertIn("aimed", gui._cascade_note("surface", "eva"))
        self.assertNotIn("aimed", gui._cascade_note("surface", "dome"))

    def test_figure_draws_every_shape(self):
        for shape in ("cylinder", "quonset", "buried"):
            spec = replace(_dome_spec(), shape=shape)
            fig = trajviz.build_figure(Path(tempfile.mkdtemp()), spec=spec)
            xy, zb, zt = trajviz._habitat_extent(spec)
            self.assertGreater(fig.layout.scene.zaxis.range[1], zt, shape)
            self.assertTrue(any(t.type == "mesh3d" and t.name != "regolith layers"
                                for t in fig.data), shape)

    def test_time_of_flight_scored(self):
        text = self._text()
        tags = set(re.findall(r'b:Sc/(\w+)/IncludeTimeOfFlight = "true"', text))
        self.assertTrue(tags)
        self.assertEqual(tags, set(re.findall(r's:Sc/(\w+)/Quantity\s*=\s*"PhaseSpace"', text)))


class PhspParsing(unittest.TestCase):
    HEADER = """TOPAS ASCII Phase Space

Number of Original Histories: 3
Columns of data are as follows:
 1: Position X [cm]
 2: Position Y [cm]
 3: Position Z [cm]
 4: Direction Cosine X
 5: Direction Cosine Y
 6: Energy [MeV]
 7: Weight
 8: Particle Type (in PDG Format)
 9: Flag to tell if Third Direction Cosine is Negative (1 means true)
10: Flag to tell if this is the First Scored Particle from this History (1 means true)
11: Time of Flight [ns]
12: Event ID
13: Track ID
14: Parent ID
"""

    def _write(self, rows, header=True):
        d = Path(tempfile.mkdtemp())
        (d / "ps_T0.phsp").write_text("\n".join(" ".join(map(str, r)) for r in rows) + "\n")
        if header:
            (d / "ps_T0.header").write_text(self.HEADER)
        return d

    def test_header_columns_and_tof_order(self):
        # one inward primary: crosses at r=800 (t=1), r=600 (t=2), then out at r=700 (t=9)
        rows = [(0, 0, 700, 0, 0, 90, 1, 2212, 0, 0, 9.0, 4, 1, 0),
                (0, 0, 800, 0, 0, 100, 1, 2212, 1, 1, 1.0, 4, 1, 0),
                (0, 0, 600, 0, 0, 95, 1, 2212, 1, 0, 2.0, 4, 1, 0)]
        d = self._write(rows)
        self.assertEqual(trajviz.phsp_columns(d / "ps_T0.phsp"),
                         {"tof": 10, "event": 11, "track": 12, "parent": 13})
        (t,) = trajviz.load_tracks(d)
        self.assertEqual([p[2] for p in t.pts], [800, 600, 700])
        self.assertEqual(t.energy0, 100)
        self.assertEqual(t.parent, 0)

    def test_legacy_layout_without_header(self):
        rows = [(0, 0, 600, 0, 0, 95, 1, 2212, 1, 0, 4, 1, 0),
                (0, 0, 800, 0, 0, 100, 1, 2212, 1, 1, 4, 1, 0)]
        d = self._write(rows, header=False)
        (t,) = trajviz.load_tracks(d)
        self.assertEqual([p[2] for p in t.pts], [800, 600])   # outside-in
        self.assertEqual(t.energy0, 100)


if __name__ == "__main__":
    unittest.main()
