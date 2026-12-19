"""Free-flying orbit mode (CANDIDATE): full-sphere GCR sky with a Moon cone,
closed dome module with no regolith, vacuum thin-wall kernel x 2(1 - f), SPE from
the open 4 pi. Pure geometry and bookkeeping, target-blind; the surface defaults
must stay unchanged."""
import math
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from lunarsim import bridge, dosimetry, geometry
from lunarsim.bridge import FULL_RUN, SPEScenario
from lunarsim.spec import HabitatSpec, WallLayer

NRHO_F = 0.0015


def _ms():
    return dosimetry._load_make_source()


def _al(shape="dome", t_cm=0.75):
    kw = {"burial_depth_cm": 100.0} if shape == "buried" else {}
    return HabitatSpec(name="o", shape=shape, inner_radius_cm=250.0,
                       walls=[WallLayer("aluminium", t_cm)], **kw)


def _scn(sky=0.5):
    return SPEScenario(name="t", event="feb1956", fluence_cm2=1.0, sky_fraction=sky)


class MoonCone(unittest.TestCase):
    def test_fraction_and_factor(self):
        ms = _ms()
        self.assertAlmostEqual(ms.moon_block_fraction(100.0), 0.3373, places=4)
        self.assertEqual(ms.moon_block_halfangle_deg(0.0), 0.0)
        self.assertAlmostEqual(ms.moon_block_halfangle_deg(NRHO_F), 4.439, places=3)
        for f in (0.0, NRHO_F, 0.3373):
            self.assertAlmostEqual(ms.full_sky_factor(f), dosimetry.orbit_sky_factor(f),
                                   places=14)
        self.assertEqual(dosimetry.orbit_sky_factor(0.0), 2.0)
        for bad in (-0.01, 0.5, 0.7):
            with self.assertRaises(ValueError):
                ms.full_sky_factor(bad)
            with self.assertRaises(ValueError):
                dosimetry.orbit_sky_factor(bad)


class FullSkySource(unittest.TestCase):
    def test_band_shares(self):
        ms = _ms()
        for f in (0.0, NRHO_F, 0.3):
            s = ms.full_sky_band_shares(6, f)
            self.assertEqual(len(s), 12)
            self.assertAlmostEqual(sum(s), 1.0, places=12)
        s0 = ms.full_sky_band_shares(6, 0.0)
        for up, lo in zip(s0[:6], s0[6:]):          # f = 0 mirrors the upper sky
            self.assertAlmostEqual(up, lo, places=12)
        # lower bands sum to cos(beta) = 1 - 2f of a hemisphere
        self.assertAlmostEqual(sum(ms.lower_band_raw(6, 0.3)), 1.0 - 0.6, places=12)

    def test_lower_rings_clear_the_moon(self):
        ms = _ms()
        for f in (0.0, NRHO_F, 0.3373):
            beta = ms.moon_block_halfangle_deg(f)
            for r in range(6):
                z = ms.lower_ring_zenith_deg(r, 6, f)
                self.assertGreater(z, 90.0)
                self.assertLess(z, 180.0 - beta)

    def test_histories_preserved(self):
        ms = _ms()
        up = ms.ring_histories(6, 12, 140)
        full = ms.ring_histories(6, 12, 140, sky="full", moon_block=NRHO_F)
        self.assertEqual(len(full), 12)
        self.assertEqual(sum(map(sum, full)), sum(map(sum, up)))

    def test_moon_block_needs_full_sky_any_scheme(self):
        ms = _ms()
        for scheme in ("equal", "solidangle"):
            with self.assertRaises(ValueError):
                ms.ring_histories(6, 12, 140, scheme, moon_block=NRHO_F)

    def test_default_block_unchanged(self):
        ms = _ms()
        a = ms.gcr_block(6, 12, 400.0, 140, ring_weights="solidangle")
        b = ms.gcr_block(6, 12, 400.0, 140, ring_weights="solidangle",
                         sky="upper", moon_block=0.0)
        self.assertEqual(a, b)
        full = ms.gcr_block(6, 12, 400.0, 140, ring_weights="solidangle",
                            sky="full", moon_block=NRHO_F)
        n = lambda t: len(set(re.findall(r"So/(\w+)/Type", t)))
        self.assertEqual(n(full), 2 * n(a))

    def test_bridge_cmd(self):
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(bridge.subprocess, "run", fake_run):
            bridge.generate_source(Path(d), FULL_RUN)
            self.assertNotIn("--sky", seen["cmd"])
            bridge.generate_source(Path(d), replace(FULL_RUN, orbit=True,
                                                    moon_block=NRHO_F))
            c = seen["cmd"]
            self.assertEqual(c[c.index("--sky") + 1], "full")
            self.assertEqual(float(c[c.index("--moon-block") + 1]), NRHO_F)


class OrbitWorld(unittest.TestCase):
    def test_closed_dome(self):
        surf = geometry.build_geometry(_al())
        orb = geometry.build_geometry(_al(), orbit=True)
        self.assertNotIn("DTheta = 180", surf.replace("  ", " "))
        self.assertRegex(orb, r"DTheta\s*=\s*180")
        self.assertEqual(surf, geometry.build_geometry(_al(), orbit=False))

    def test_ground_bound_shapes_refused(self):
        for shape in ("quonset", "buried"):
            with self.assertRaises(ValueError):
                geometry.build_geometry(_al(shape), orbit=True)
            with self.assertRaises(ValueError):
                geometry.check_orbit_shape(_al(shape))
        for shape in ("dome", "cylinder"):
            geometry.check_orbit_shape(_al(shape))

    def test_closed_cylinder(self):
        cyl = _al("cylinder")
        surf = geometry.build_geometry(cyl)
        orb = geometry.build_geometry(cyl, orbit=True)
        # surface cylinder: unchanged, no floor, hemisphere gauge
        self.assertEqual(surf, geometry.build_geometry(cyl, orbit=False))
        self.assertNotRegex(surf, r"Ge/Floor\d+/")
        self.assertRegex(surf, r"Ge/OuterShell/DTheta\s*=\s*90")
        # orbit: floor caps mirror the roof caps, full-sphere gauge
        self.assertRegex(orb, r"Ge/Floor0/")
        self.assertRegex(orb, r"Ge/OuterShell/DTheta\s*=\s*180")
        roof = float(re.search(r"d:Ge/Cap0/TransZ\s*=\s*(-?[\d.]+)", orb).group(1))
        floor = float(re.search(r"d:Ge/Floor0/TransZ\s*=\s*(-?[\d.]+)", orb).group(1))
        H = cyl.effective_height_cm
        self.assertAlmostEqual(roof - H, -floor, places=3)
        names = geometry.wall_component_names(cyl, orbit=True)
        self.assertIn("Floor0", names)
        self.assertNotIn("Floor0", geometry.wall_component_names(cyl))

    def test_shell_mass_closes_the_module(self):
        dome, cyl = _al(), _al("cylinder")
        self.assertAlmostEqual(dome.shell_mass_kg(orbit=True),
                               2 * dome.shell_mass_kg(), places=6)
        cap = cyl.shell_mass_kg(orbit=True) - cyl.shell_mass_kg()
        self.assertGreater(cap, 0.0)
        # the added floor is the roof's mass: closed - open == open - barrel-only
        self.assertAlmostEqual(cyl.shell_mass_kg(orbit=True) - cyl.shell_mass_kg(),
                               dome.shell_mass_kg(), places=6)

    def test_environment_drops_regolith(self):
        src = bridge.ENV_INCLUDE.read_text()
        txt = bridge.orbit_environment_text(src)
        self.assertIsNone(re.search(r"(?m)^\s*\w+:Ge/RegolithL[123]/", txt))
        self.assertIn("Ge/RegolithL1", src)
        for mat in re.findall(r"(?m)^\s*\w+:Ma/(\w+)/", src):
            self.assertIn(f"Ma/{mat}/", txt)

    def test_environment_refuses_leftover_ground(self):
        src = bridge.ENV_INCLUDE.read_text() + "\nd:Ge/Floor/HLZ = 1 m\n"
        with self.assertRaises(ValueError):
            bridge.orbit_environment_text(src)

    def test_write_environment(self):
        with tempfile.TemporaryDirectory() as d:
            p = bridge.write_environment(Path(d), FULL_RUN)
            self.assertEqual(p.read_text(), bridge.ENV_INCLUDE.read_text())
            p = bridge.write_environment(Path(d), replace(FULL_RUN, orbit=True))
            self.assertNotIn("Ge/RegolithL1/Type", p.read_text())

    def test_orbit_with_horizon_refused(self):
        t = replace(FULL_RUN, orbit=True, horizon_deg=10.0)
        with self.assertRaises(ValueError):
            bridge.build_parameter_file(_al(), t, "gcr_source.txt",
                                        "lunar_environment.txt")


class FloodNormalisation(unittest.TestCase):
    def test_sky_open(self):
        t = replace(FULL_RUN, orbit=True, moon_block=NRHO_F)
        self.assertAlmostEqual(dosimetry._sky_open(SimpleNamespace(tier=t)),
                               2.0 * (1.0 - NRHO_F), places=14)
        self.assertEqual(dosimetry._sky_open(SimpleNamespace(tier=FULL_RUN)), 1.0)

    def test_stamp(self):
        t = replace(FULL_RUN, orbit=True, moon_block=NRHO_F)
        self.assertEqual(dosimetry.horizon_stamp(t), {"orbit": True, "moon_block": NRHO_F})
        self.assertEqual(dosimetry.horizon_stamp(FULL_RUN), {})


class ThinWallOrbit(unittest.TestCase):
    def test_twice_the_vacuum_kernel(self):
        spec = _al(t_cm=0.75)
        vac = dosimetry.fold_gcr_thinwall(spec, 400.0, vacuum=True)
        surf = dosimetry.assess_gcr_thinwall(spec, 365.25, 400.0)
        orb = dosimetry.assess_gcr_thinwall(spec, 365.25, 400.0, orbit=True,
                                            moon_block=0.0)
        self.assertAlmostEqual(orb.dose_rate_gy_s, 2.0 * vac["D_eff_gy_s"], places=20)
        self.assertAlmostEqual(orb.annual_msv / surf.annual_msv,
                               2.0 * vac["E_sv_s"] /
                               dosimetry.fold_gcr_thinwall(spec, 400.0)["E_sv_s"],
                               places=10)
        self.assertTrue(orb.provenance["kernel"].endswith("_prefloor.json"))
        self.assertTrue(orb.provenance["orbit"])
        self.assertFalse(surf.provenance["kernel"].endswith("_prefloor.json"))
        # the surface number carries the albedo lift, the orbit/2 does not
        self.assertLess(orb.annual_msv / 2.0, surf.annual_msv)
        nrho = dosimetry.assess_gcr_thinwall(spec, 365.25, 400.0, orbit=True,
                                             moon_block=NRHO_F)
        self.assertAlmostEqual(nrho.annual_msv / orb.annual_msv, 1.0 - NRHO_F,
                               places=10)

    def test_orbit_with_horizon_refused(self):
        with self.assertRaises(ValueError):
            dosimetry.assess_gcr_thinwall(_al(), 365.25, 400.0, horizon_deg=10.0,
                                          orbit=True)

    def test_vacuum_kernel_guards(self):
        K = {"meta": {"floor_lift": True}}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "k.json"
            with self.assertRaises(FileNotFoundError):
                dosimetry._vacuum_kernel(p, K)
        same = {"meta": {}}
        self.assertIs(dosimetry._vacuum_kernel(Path("x.json"), same)[1], same)


class SpeOrbit(unittest.TestCase):
    def test_scenario(self):
        o = dosimetry.spe_orbit_scenario(replace(_scn(), horizon_deg=20.0), NRHO_F)
        self.assertTrue(o.orbit)
        self.assertEqual(o.horizon_deg, 0.0)
        self.assertAlmostEqual(o.sky_fraction, 1.0 - NRHO_F, places=14)

    def test_fold_about_twice_surface(self):
        spec = _al(t_cm=2.0)
        s = dosimetry.fold_spe(_scn(), spec)
        o = dosimetry.fold_spe(dosimetry.spe_orbit_scenario(_scn(), 0.0), spec)
        self.assertTrue(o["orbit"])
        self.assertFalse(s["orbit"])
        for shell in s["shells"]:
            self.assertAlmostEqual(o["shells"][shell]["D"][0] / s["shells"][shell]["D"][0],
                                   2.0, places=9)

    def test_skin_most_exposed_is_body_average_lower_bound(self):
        # the surface factor is mostly the up-vs-down angular ratio, which an
        # isotropic full sky removes: orbit shows x1 as a lower bound, not x~2
        from lunarsim import headline_context
        res = SimpleNamespace(spec=_al(t_cm=2.0))
        s = dosimetry.assess_spe(res, _scn())
        o = dosimetry.assess_spe(res, dosimetry.spe_orbit_scenario(_scn(), 0.0))
        self.assertGreater(s.skin_max_factor, 1.5)
        self.assertEqual(o.skin_max_factor, 1.0)
        self.assertEqual(o.skin_max_held, "orbit")
        self.assertAlmostEqual(o.skin_max_mgy_eq, o.skin_mgy_eq, places=12)
        self.assertTrue(o.skin_max_lower_bound)
        self.assertFalse(s.skin_max_lower_bound and not s.horizon_deg
                         and s.skin_max_held == "orbit")
        text, loud = headline_context.spe_skin_note(o)
        self.assertTrue(loud)
        self.assertIn("orbit", text)
        self.assertNotIn("upward-facing", text)



class CascadeOrbit(unittest.TestCase):
    """GUI cascade in orbit: no regolith, full sphere sky, closed shells."""

    def _text(self, **kw):
        from lunarsim import trajviz
        d = tempfile.mkdtemp()
        run = trajviz.build_cascade_run(_al(), d, n_histories=40, **kw)
        txt = "\n".join(l.split("#", 1)[0] for l in run.read_text().splitlines())
        env = (Path(d) / "lunar_environment.txt")
        env_t = env.read_text() if env.exists() else ""
        env_t = "\n".join(l.split("#", 1)[0] for l in env_t.splitlines())
        return run.read_text(), txt, env_t

    def test_orbit_strips_ground(self):
        raw, txt, env = self._text(orbit=True, moon_block=NRHO_F)
        self.assertIn("ORBIT", raw[:2000])
        both = txt + "\n" + env
        self.assertNotRegex(both, r"s:Ge/RegolithL\d/(Type|Material)")
        self.assertNotRegex(txt, r"s:Sc/G[123]\w*/")
        self.assertIn("180", " ".join(re.findall(r"d:Ge/\w+/DTheta\s*=\s*([\d.]+)", txt)))

    def test_orbit_fires_from_below_the_horizon(self):
        def tilts(txt):
            return [float(t) for t in re.findall(r"d:Ge/GAim\d+/RotY\s*=\s*(-?[\d.]+)", txt)]
        orb = tilts(self._text(orbit=True, moon_block=NRHO_F)[1])
        surf = tilts(self._text()[1])
        self.assertTrue(surf and orb)
        self.assertLess(max(surf), 90.0)
        self.assertGreater(max(orb), 90.0)
        self.assertLess(max(orb), 180.0)

    def test_orbit_cylinder_shells(self):
        from lunarsim import trajviz
        d = tempfile.mkdtemp()
        run = trajviz.build_cascade_run(_al("cylinder"), d, n_histories=40,
                                        orbit=True, moon_block=NRHO_F)
        txt = run.read_text()
        self.assertRegex(txt, r"Ge/Floor0/")
        self.assertNotRegex(txt, r"s:Ge/RegolithL\d/Type")

    def test_surface_unchanged(self):
        raw, txt, _ = self._text()
        self.assertNotIn("ORBIT", raw[:2000])
        self.assertRegex(txt, r"RegolithL1")


class GuiOrbitHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lunarsim import gui
        cls.g = gui

    def _job(self, orbit=False, f=0.0, spe=None):
        from dataclasses import make_dataclass
        Job = make_dataclass("Job", ["tier", "spe"])
        return Job(SimpleNamespace(orbit=orbit, moon_block=f), spe)

    def test_orbit_block(self):
        g = self.g
        self.assertIsNone(g._orbit_block("surface"))
        self.assertIsNone(g._orbit_block(None))
        self.assertIsNone(g._orbit_block("bogus"))
        self.assertAlmostEqual(g._orbit_block("nrho"), NRHO_F)
        llo = 0.5 * (1 - math.sqrt(1 - (1737.4 / 1837.4) ** 2))
        self.assertAlmostEqual(g._orbit_block("llo"), llo, places=6)
        self.assertEqual(g.ORBIT_DEFAULT, "surface")

    def test_spe_scenario_orbit_is_open_sphere(self):
        g = self.g
        s = g._spe_scenario("feb1956", 0.5, 20, "nrho")
        self.assertTrue(s.orbit)
        self.assertAlmostEqual(s.sky_fraction, 1.0)
        self.assertEqual(s.horizon_deg, 0.0)
        surf = g._spe_scenario("feb1956", 0.5, None)
        self.assertFalse(getattr(surf, "orbit", False))
        self.assertAlmostEqual(surf.sky_fraction, 0.5)

    def test_job_kw_and_notes(self):
        g = self.g
        self.assertEqual(g._job_orbit_kw(self._job()), {})
        self.assertIsNone(g._orbit_note_text(self._job(), kernel=True))
        kw = g._job_orbit_kw(self._job(True, NRHO_F))
        self.assertEqual(kw, {"orbit": True, "moon_block": NRHO_F})
        k = g._orbit_note_text(self._job(True, NRHO_F), kernel=True)
        fl = g._orbit_note_text(self._job(True, NRHO_F), kernel=False)
        self.assertIn("no-ground", k)
        self.assertIn("~4% below the kernel", fl)
        self.assertNotIn("albedo", k)
        self.assertIn("albedo", g._orbit_note_text(self._job(True, 0.337), kernel=True))

    def test_size_note_drops_floor_transfer_in_orbit(self):
        g = self.g
        surf = g._thinwall_size_note(True, 0.0, "transferred")
        self.assertIn(g._FLOOR_TRANSFER_NOTE, surf[1])
        orb = g._thinwall_size_note(True, 0.0, "transferred", orbit_note="ORB")
        self.assertNotIn(g._FLOOR_TRANSFER_NOTE, orb[1])
        self.assertIn("ORB", orb[1])
        self.assertIsNone(g._thinwall_size_note(True, 0.0, None))

    def test_selected_spe_keeps_orbit(self):
        g = self.g
        sc = g._spe_scenario("feb1956", None, None, "nrho")
        job = self._job(True, NRHO_F, spe=sc)
        job2 = g._job_with_selected_spe(job, "oct1989", 0.5)
        self.assertTrue(job2.spe.orbit)
        self.assertAlmostEqual(job2.spe.sky_fraction, 1.0)
        self.assertNotEqual(job2.spe.event, sc.event)


class GuiOrbitControls(unittest.TestCase):
    """Location first: orbit offers only the closed modules and hides the
    surface-only controls (regolith site, horizon, SPE sky)."""
    @classmethod
    def setUpClass(cls):
        from lunarsim import gui
        cls.g = gui

    def test_orbit_wording(self):
        g = self.g
        self.assertEqual(g._orbit_short("nrho"), "NRHO orbit")
        self.assertEqual(g._orbit_short("llo"), "low lunar orbit")
        self.assertEqual(g._orbit_short("surface"), "lunar mission")
        self.assertIn("ground", g._cascade_note("surface"))
        self.assertIn("no ground", g._cascade_note("nrho"))
        self.assertNotIn("horizon", g._cascade_note("llo"))

    def test_shape_options(self):
        g = self.g
        orb = [o["value"] for o in g._shape_options("nrho")]
        self.assertEqual(orb, ["cylinder", "dome"])
        surf = [o["value"] for o in g._shape_options("surface")]
        self.assertIn("quonset", surf)
        self.assertIn("buried", surf)
        self.assertIn("eva", surf)

    def test_location_controls(self):
        g = self.g
        opts, shape, note, *styles, pstyle, preset = g._location_controls("nrho", "quonset")
        self.assertEqual(shape, "cylinder")
        self.assertTrue(all(s == {"display": "none"} for s in styles))
        self.assertIn("Free-flying", note)
        self.assertEqual(pstyle, {})            # station presets shown in orbit
        self.assertIs(preset, g.no_update)      # and the user's pick is kept
        _, shape, _, *_ = g._location_controls("nrho", "dome")
        self.assertIs(shape, g.no_update)
        opts, shape, note, *styles, pstyle, preset = g._location_controls("surface", "cylinder")
        self.assertIs(shape, g.no_update)
        self.assertTrue(all(s == {} for s in styles))
        self.assertEqual(pstyle, {"display": "none"})
        self.assertEqual(preset, "custom")      # back on the ground: no preset

    def test_station_presets(self):
        g = self.g
        from lunarsim.spec import MATERIALS
        self.assertIn("custom", g.STATION_PRESETS)
        self.assertEqual(g.STATION_PRESET_DEFAULT, "custom")
        self.assertIsNone(g._station_preset_fill("custom"))
        self.assertIsNone(g._station_preset_fill("no-such-preset"))   # falls back

        def areal(fill):
            _, _, _, active, mats, thks = fill
            return sum(MATERIALS[mats[i]]["density"] * float(thks[i]) / 10.0
                       for i in active)

        shape, r, length, active, mats, thks = fill = g._station_preset_fill("pressurised")
        self.assertEqual((shape, r, length, active), ("cylinder", 2.0, 6.0, [0]))
        self.assertEqual(mats[0], "aluminium")
        self.assertAlmostEqual(areal(fill), 5.0, delta=0.05)          # Wilson equipped room
        self.assertEqual(len(mats), g.MAX_LAYERS)

        shape, r, length, active, mats, thks = fill = g._station_preset_fill("shelter", 3)
        self.assertEqual((shape, active), ("cylinder", [0, 1]))
        self.assertEqual(mats[:2], ["water", "aluminium"])            # water lines the inside
        self.assertAlmostEqual(areal(fill), 10.0, delta=0.05)         # Wilson storm shelter
        self.assertEqual(len(mats), 3)

    def test_station_preset_callback(self):
        g = self.g
        fn = getattr(g._apply_station_preset, "__wrapped__", g._apply_station_preset)
        out = fn("custom", ["aluminium"] * 4)
        self.assertTrue(all(o is g.no_update for o in out[1:5]))
        self.assertEqual(out[5], [g.no_update] * 4)
        out = fn("pressurised", ["aluminium"] * 4)
        self.assertEqual(out[1:5], ("cylinder", 2.0, 6.0, [0]))
        self.assertEqual(len(out[5]), 4)

    def test_previews_have_no_ground_in_orbit(self):
        g = self.g
        for shape in ("dome", "cylinder"):
            spec = _al(shape)
            names = [t.name for t in g.wireframe_3d(spec, orbit=True).data]
            self.assertNotIn("Ground level", names)
            self.assertIn("Ground level", [t.name for t in g.wireframe_3d(spec).data])
            surf = g.cross_section(spec)
            orb = g.cross_section(spec, orbit=True)
            self.assertTrue(any(sh.type == "rect" for sh in surf.layout.shapes))
            self.assertFalse(any(sh.type == "rect" for sh in orb.layout.shapes))
            self.assertLess(orb.layout.yaxis.range[0], 0.0)


class RegolithTypeLabelsTest(unittest.TestCase):
    """2026-12-16: the regolith option is a soil type, not a latitude."""

    def test_labels_and_examples(self):
        from lunarsim import gui
        from lunarsim.spec import REGOLITH_SITES
        self.assertEqual(gui.SITE_LABELS, {"mare": "Mare (basaltic)",
                                           "highland": "Highland (anorthositic)"})
        for s in REGOLITH_SITES:
            self.assertTrue(gui._regolith_example(s).startswith("e.g. "))
        for lab in gui.SITE_LABELS.values():
            self.assertNotRegex(lab.lower(), "equator|polar")


if __name__ == "__main__":
    unittest.main()


class OrbitGate(unittest.TestCase):
    """CAL 1.0 + orbit hand-off at 50 g/cm2 (2026-12-19, user decision)."""

    def _ad(self, g_cm2):
        return _al(t_cm=g_cm2 / 2.699)

    def test_cal_is_geometric(self):
        self.assertEqual(dosimetry.OUTER_GAUGE_ANCHOR_CAL, 1.0)
        self.assertAlmostEqual(dosimetry.OUTER_GAUGE_ANCHOR_CAL_HISTORICAL, 0.94932,
                               places=4)

    def test_crossover(self):
        s = self._ad(30.0)
        self.assertEqual(dosimetry.gcr_crossover_gcm2(s, orbit=True), 50.0)
        self.assertLess(dosimetry.gcr_crossover_gcm2(s), 25.0)

    def test_30_gcm2_kernel_only_in_orbit(self):
        s = self._ad(30.0)
        self.assertTrue(dosimetry._gcr_thinwall_applies(s, orbit=True))
        self.assertFalse(dosimetry._gcr_thinwall_applies(s))

    def test_thick_orbit_goes_to_flood(self):
        self.assertFalse(dosimetry._gcr_thinwall_applies(self._ad(60.0), orbit=True))

    def test_thin_unchanged(self):
        s = self._ad(10.0)
        self.assertTrue(dosimetry._gcr_thinwall_applies(s))
        self.assertTrue(dosimetry._gcr_thinwall_applies(s, orbit=True))

    def test_kernel_only_job_uses_orbit_tier(self):
        from lunarsim import jobs
        s = self._ad(30.0)
        surf = jobs.Job(id="x", spec=s, tier=jobs.QUICK_LOOK, target_rel_err=0.1,
                        max_batches=8, composition=True)
        orb = jobs.Job(id="y", spec=s, tier=replace(jobs.QUICK_LOOK, orbit=True,
                                                    moon_block=NRHO_F),
                       target_rel_err=0.1, max_batches=8, composition=True)
        self.assertFalse(jobs.kernel_only_applies(surf))
        self.assertTrue(jobs.kernel_only_applies(orb))

    def test_orbit_confidence(self):
        lo = dosimetry.areal_density_confidence(30.0, orbit=True)
        hi = dosimetry.areal_density_confidence(60.0, orbit=True)
        self.assertIn("orbit", str(lo).lower())
        self.assertIn("orbit", str(hi).lower())
