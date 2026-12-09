"""Per-material SPE depth kernels (polyethylene, EVA suit): harness + dosimetry dispatch.

No TOPAS: the harness side checks material switching, CSDA node placement and the
emit/collect/merge round trip on fake outputs; the dosimetry side checks that a
design folds on its own material kernel when one is shipped and in range, and falls
back to the Al kernel (amber) otherwise."""
import contextlib
import copy
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lunarsim import dosimetry
from lunarsim.dosimetry import SPEScenario
from lunarsim.kernel_gen import config
from lunarsim.spec import HabitatSpec, WallLayer, eva_suit_spec

_REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "spe_depth_kernel_mat", _REPO / "paper" / "spe_depth_kernel.py")
sdk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sdk)


def _fake_outputs(out, man, scale=1.0):
    for r in man["runs"]:
        d = out / "runs" / r["name"]
        for o, *_ in config.SHELLS:
            for q in sdk.QUANTS:
                v = (scale * 1e-9 * (1 + r.get("node", 0))
                     * (1.01 if r["seed"] % 2 else 0.99)
                     * sdk.phi_ff(r["wall_gcm2"]))
                (d / f"{sdk.csv_name(o, q)}.csv").write_text(f"# x\n{v!r}\n")


class MaterialSwitch(unittest.TestCase):
    def tearDown(self):
        sdk.set_material("aluminium")

    def test_aluminium_names_unchanged(self):
        sdk.set_material("aluminium")
        self.assertEqual(sdk.DEST.name, "spe_proton_kernel_depth.json")
        self.assertEqual(sdk.DEPTHS_GCM2[-1], 200.0)
        self.assertEqual(sdk.run_name(50.0, 3, 1), "spe_aluminium_w50_n3_s1")

    def test_material_setup(self):
        sdk.set_material("polyethylene")
        self.assertEqual(sdk.DEPTHS_GCM2[-1], 75.0)
        self.assertTrue(sdk.DEST.name.endswith("_poly_candidate.json"))
        self.assertTrue(sdk.run_name(5.0, 0, 0).startswith("spe_polyethylene_"))
        sdk.set_material("evasuit")
        self.assertEqual(sdk.DEPTHS_GCM2, [0.0, 0.25, 0.5, 1.0, 2.0])
        with self.assertRaises(SystemExit):
            sdk.set_material("lead")

    def test_geometry_cap(self):
        # every grid depth fits the source sphere and world (spot 130 cm @ 75 poly)
        for m in ("polyethylene", "evasuit"):
            for d in sdk.MATERIAL_SETUP[m]["depths"]:
                self.assertLess(sdk.shell_outer_cm(d, m), config.BEAM_RADIUS_CM)
                self.assertLess((config.BEAM_RADIUS_CM ** 2 + sdk.spot_cm(d, m) ** 2) ** 0.5,
                                sdk.WORLD_HALF_CM)
        self.assertEqual(sdk.spot_cm(75.0, "polyethylene"), 130.0)
        sdk.build_param_file(75.0, 200.0, 1, material="polyethylene")


class Csda(unittest.TestCase):
    def test_water_matches_pstar(self):
        # NIST PSTAR CSDA water: 7.718 @100, 25.96 @200 MeV (g/cm2)
        self.assertAlmostEqual(sdk.csda_range(100.0, "water"), 7.72, delta=0.15)
        self.assertAlmostEqual(sdk.csda_range(200.0, "water"), 25.96, delta=0.4)
        self.assertAlmostEqual(sdk.csda_range(100.0, "aluminium"), 9.98, delta=0.2)

    def test_inverse_and_suit(self):
        e = sdk.energy_for_range(10.0, "polyethylene")
        self.assertAlmostEqual(sdk.csda_range(e, "polyethylene"), 10.0, delta=0.01)
        za, i_ev = sdk._za_i("evasuit")
        self.assertTrue(0.50 < za < 0.54 and 60 < i_ev < 95, (za, i_ev))

    def test_threshold_plan_inside_window(self):
        plan = sdk.threshold_plan(depths=[20.0], material="polyethylene")
        lo, hi = sdk.threshold_window(20.0, "polyethylene")
        new = [e for e, first, n in plan[20.0]]
        self.assertTrue(new)
        self.assertFalse(set(new) & set(sdk.NODES_MEV))
        self.assertTrue(all((f, n) == (1, sdk.SEEDS) for _, f, n in plan[20.0]))
        # every new node sits in a base interval touching the padded window
        self.assertTrue(all(lo / sdk.THRESH_PAD / 3 < e < hi * sdk.THRESH_PAD * 3
                            for e in new), (lo, hi, new))


class EvaRoundTrip(unittest.TestCase):
    def tearDown(self):
        sdk.set_material("aluminium")

    def test_emit_collect_threshold_merge(self):
        sdk.set_material("evasuit")
        with tempfile.TemporaryDirectory() as td, \
                contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            base, thr, dest = td / "base", td / "thr", td / "k.json"
            sdk.emit(base, depths=[0.0, 0.5], seeds=2)
            man = json.loads((base / "manifest.json").read_text())
            self.assertEqual(man["material"], "evasuit")
            _fake_outputs(base, man)
            K = sdk.collect(base, dest)
            self.assertEqual(K["meta"]["material"], "evasuit")
            self.assertEqual(K["meta"]["depths_gcm2"], [0.0, 0.5])
            plan = sdk.threshold_plan(depths=[0.5], seeds=2)
            n = sdk.topup_emit(thr, dest, plan, hist0=sdk.HIST0)
            self.assertGreater(n, 0)
            _fake_outputs(thr, json.loads((thr / "manifest.json").read_text()))
            M = sdk.topup_merge(dest, thr, dest)
            self.assertGreater(len(M["meta"]["nodes_mev"]), len(sdk.NODES_MEV))
            # Al collect refuses an evasuit batch
            sdk.set_material("aluminium")
            with self.assertRaises(SystemExit):
                sdk.collect(base, td / "x.json")


class PolyAddDepths(unittest.TestCase):
    """adddepths: a new depth inside the grid is measured (base + threshold nodes)
    and merged as a full point; existing depths keep their own measurements."""

    def tearDown(self):
        sdk.set_material("aluminium")

    def test_add_depth_round_trip(self):
        sdk.set_material("polyethylene")
        self.assertEqual(sdk.MATERIAL_SETUP["polyethylene"]["add_depths"], [0.5, 1.0])
        with tempfile.TemporaryDirectory() as td, \
                contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            base, add, dest = td / "base", td / "add", td / "k.json"
            sdk.emit(base, depths=[0.0, 2.0], seeds=2)
            _fake_outputs(base, json.loads((base / "manifest.json").read_text()))
            K0 = sdk.collect(base, dest)
            for bad in ([2.0], [5.0]):                    # existing / outside grid
                with self.assertRaises(SystemExit):
                    sdk.adddepths_plan(K0, bad, seeds=2)
            plan = sdk.adddepths_plan(K0, [1.0], seeds=2)
            es = [e for e, _, _ in plan[1.0]]
            self.assertTrue(set(sdk.NODES_MEV) <= set(es))
            self.assertGreater(len(es), len(sdk.NODES_MEV))          # threshold nodes
            sdk.topup_emit(add, dest, plan, new_depths=plan)
            man = json.loads((add / "manifest.json").read_text())
            self.assertEqual(man["new_depths"], [1.0])
            _fake_outputs(add, man)
            M = sdk.topup_merge(dest, add, dest)
            self.assertEqual(M["meta"]["depths_gcm2"], [0.0, 1.0, 2.0])
            self.assertEqual([p["wall_gcm2"] for p in M["H"]["points"]], [0.0, 1.0, 2.0])
            p1 = M["H"]["points"][1]
            self.assertEqual(p1["added_by"], str(add))
            self.assertEqual(p1["phi_ff_cm2"], sdk.phi_ff(1.0))
            self.assertEqual(len(p1["R"]["skin"]["D"]), len(M["meta"]["nodes_mev"]))
            self.assertEqual(p1["filled_mev"], [])        # it measured the whole union
            # base depths keep their measured values, new nodes filled in E only
            p0 = M["H"]["points"][0]
            self.assertEqual(sorted(p0["filled_mev"]), sorted(set(es) - set(sdk.NODES_MEV)))
            j = M["meta"]["nodes_mev"].index(sdk.NODES_MEV[3])
            self.assertEqual(p0["R"]["skin"]["D"][j],
                             K0["H"]["points"][0]["R"]["skin"]["D"][3])
            # merging the same batch again refuses (depth now exists)
            with self.assertRaises(SystemExit):
                sdk.topup_merge(dest, add, dest)
            # a plain top-up at a depth the kernel lacks still refuses
            plain = td / "plain"
            sdk.topup_emit(plain, dest, {5.0: [(30.0, 1, 2)]})
            _fake_outputs(plain, json.loads((plain / "manifest.json").read_text()))
            with self.assertRaises(SystemExit):
                sdk.topup_merge(dest, plain, dest)
            # the dosimetry depth interpolation now uses the measured point at 1.0
            self.assertEqual(dosimetry._spe_depth_point(M, 1.0)["R"], p1["R"])


class PolyExtend(unittest.TestCase):
    """adddepths --extend (2026-12-09): poly depths ABOVE the 75 g/cm2 grid, with a
    larger source stand-off where the 200 cm sphere no longer fits."""

    def tearDown(self):
        sdk.set_material("aluminium")

    def test_standoff_unchanged_where_it_fits(self):
        for m, st in sdk.MATERIAL_SETUP.items():
            for d in st["depths"] + st.get("add_depths", []):
                self.assertEqual(sdk.beam_radius_cm(d, m), config.BEAM_RADIUS_CM, (m, d))
                self.assertEqual(sdk.world_half_cm(d, m), sdk.WORLD_HALF_CM, (m, d))
        txt = sdk.build_param_file(75.0, 200.0, 1, material="polyethylene")
        self.assertIn(f"d:Ge/BeamRadius = {config.BEAM_RADIUS_CM:.1f} cm", txt)
        self.assertNotIn("stand-off", txt)

    def test_extended_geometry_fits(self):
        ext = sdk.MATERIAL_SETUP["polyethylene"]["extend_depths"]
        self.assertEqual(ext, [100.0, 150.0, 200.0])
        for d in ext:
            r_out = sdk.shell_outer_cm(d, "polyethylene")
            R = sdk.beam_radius_cm(d, "polyethylene")
            W = sdk.world_half_cm(d, "polyethylene")
            spot = sdk.spot_cm(d, "polyethylene")
            self.assertGreater(R, config.BEAM_RADIUS_CM)
            self.assertLess(r_out, R)
            self.assertLess((R * R + spot * spot) ** 0.5, W)
            self.assertEqual(R % sdk.STANDOFF_STEP_CM, 0.0)
            # smallest step that fits
            Rm = R - sdk.STANDOFF_STEP_CM
            self.assertFalse(r_out < Rm and (Rm * Rm + spot * spot) ** 0.5
                             < Rm + sdk.WORLD_MARGIN_CM, d)
            txt = sdk.build_param_file(d, 500.0, 1, material="polyethylene")
            self.assertIn(f"d:Ge/BeamRadius = {R:.1f} cm", txt)
            self.assertIn(f"d:Ge/World/HLX       = {W:.1f} cm", txt)
            self.assertIn("stand-off", txt)
            # same per-run free-field fluence rule (spot, histories) as every depth
            self.assertEqual(sdk.phi_ff(d, material="polyethylene"),
                             sdk.templates.phi_ff(spot, sdk.histories(d, material="polyethylene")))

    def test_extend_round_trip(self):
        sdk.set_material("polyethylene")
        with tempfile.TemporaryDirectory() as td, \
                contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            base, add, dest = td / "base", td / "ext", td / "k.json"
            sdk.emit(base, depths=[50.0, 75.0], seeds=2)
            _fake_outputs(base, json.loads((base / "manifest.json").read_text()))
            K0 = sdk.collect(base, dest)
            with self.assertRaises(SystemExit):           # inside grid without --extend
                sdk.adddepths_plan(K0, [100.0], seeds=2)
            with self.assertRaises(SystemExit):           # --extend must go above
                sdk.adddepths_plan(K0, [60.0], seeds=2, extend=True)
            plan = sdk.adddepths_plan(K0, [100.0, 200.0], seeds=2, extend=True)
            self.assertEqual(sorted(plan), [100.0, 200.0])
            self.assertTrue(set(sdk.NODES_MEV) <= {e for e, _, _ in plan[200.0]})
            sdk.topup_emit(add, dest, plan, new_depths=plan)
            man = json.loads((add / "manifest.json").read_text())
            self.assertEqual(man["new_depths"], [100.0, 200.0])
            self.assertEqual({p["wall_gcm2"]: p["beam_radius_cm"] for p in man["points"]},
                             {100.0: 250.0, 200.0: 950.0})
            _fake_outputs(add, man)
            M = sdk.topup_merge(dest, add, dest)
            self.assertEqual(M["meta"]["depths_gcm2"], [50.0, 75.0, 100.0, 200.0])
            p = M["H"]["points"][-1]
            self.assertEqual(p["added_by"], str(add))
            self.assertEqual(p["phi_ff_cm2"], sdk.phi_ff(200.0))
            self.assertEqual(p["beam_radius_cm"], 950.0)
            # the 75 g/cm2 point keeps its own measurements
            j = M["meta"]["nodes_mev"].index(sdk.NODES_MEV[5])
            self.assertEqual(M["H"]["points"][1]["R"]["skin"]["D"][j],
                             K0["H"]["points"][1]["R"]["skin"]["D"][5])
            # dosimetry would now treat a 150 g/cm2 poly wall as inside the grid
            with mock.patch.object(dosimetry, "_load_spe_depth_kernel", lambda m: M):
                self.assertEqual(dosimetry.spe_kernel_depth_range("polyethylene"),
                                 (50.0, 200.0))


def _scaled_kernel(material, max_depth, scale):
    """The shipped Al kernel relabelled as `material`, cut at max_depth, R x scale."""
    K = copy.deepcopy(dosimetry._load_spe_depth_kernel("aluminium"))
    K["meta"]["material"] = material
    K["H"]["points"] = [p for p in K["H"]["points"] if p["wall_gcm2"] <= max_depth]
    K["meta"]["depths_gcm2"] = [d for d in K["meta"]["depths_gcm2"] if d <= max_depth]
    for p in K["H"]["points"]:
        for key in ("R", "Rsem"):
            for o in p[key]:
                for q in p[key][o]:
                    p[key][o][q] = [scale * v for v in p[key][o][q]]
    return K


class _FakeRun:
    def __init__(self, spec):
        self.spec = spec


def _poly(cm):
    return HabitatSpec(name="p", shape="dome", inner_radius_cm=250.0,
                       walls=[WallLayer("polyethylene", cm)])


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        d = Path(self.td.name)
        paths = {"polyethylene": d / "poly.json", "evasuit": d / "eva.json"}
        paths["polyethylene"].write_text(json.dumps(_scaled_kernel("polyethylene", 75, 0.5)))
        paths["evasuit"].write_text(json.dumps(_scaled_kernel("evasuit", 2, 0.5)))
        self.paths = paths
        dosimetry._load_spe_depth_kernel.cache_clear()
        self.scn = SPEScenario(name="t", event="feb1956", fluence_cm2=1.0)

    def tearDown(self):
        dosimetry._load_spe_depth_kernel.cache_clear()
        self.td.cleanup()

    def _patched(self, paths=None):
        return mock.patch.dict(dosimetry._SPE_DEPTH_KERNEL_MATERIAL,
                               paths if paths is not None else self.paths)

    def test_absent_files_fall_back_to_al(self):
        missing = {k: Path(self.td.name) / "nope.json" for k in self.paths}
        with self._patched(missing):
            spec = _poly(10.0)
            self.assertEqual(dosimetry._spe_kernel_material(spec), "aluminium")
            self.assertTrue(dosimetry._spe_material_indicative(spec))
            self.assertEqual(dosimetry.fold_spe(self.scn, spec)["kernel_material"],
                             "aluminium")

    def test_poly_folds_on_poly_kernel(self):
        spec = _poly(10.0)                               # 9.4 g/cm2
        missing = {k: Path(self.td.name) / "nope.json" for k in self.paths}
        with self._patched(missing):                     # Al baseline even once poly ships
            al = dosimetry.fold_spe(self.scn, spec)
        dosimetry._load_spe_depth_kernel.cache_clear()
        with self._patched():
            self.assertEqual(dosimetry._spe_kernel_material(spec), "polyethylene")
            self.assertFalse(dosimetry._spe_material_indicative(spec))
            f = dosimetry.fold_spe(self.scn, spec)
            self.assertEqual(f["kernel_material"], "polyethylene")
            self.assertEqual(f["kernel_max_gcm2"], 75.0)
            for shell in f["shells"]:
                self.assertAlmostEqual(f["shells"][shell]["I"][0],
                                       0.5 * al["shells"][shell]["I"][0],
                                       delta=1e-9 * al["shells"][shell]["I"][0] + 1e-30)
            a = dosimetry.assess_spe(_FakeRun(spec), self.scn)
            self.assertEqual(a.kernel_material, "polyethylene")
            self.assertFalse(a.material_indicative)

    def test_poly_beyond_grid_uses_al(self):
        spec = _poly(100.0)                              # 94 g/cm2 > 75
        with self._patched():
            self.assertEqual(dosimetry._spe_kernel_material(spec), "aluminium")
            self.assertTrue(dosimetry._spe_material_indicative(spec))
            self.assertTrue(dosimetry._spe_kernel_calibrated(spec))   # Al grid 200

    def test_mixed_column_uses_al(self):
        spec = HabitatSpec(name="m", shape="dome", inner_radius_cm=250.0,
                           walls=[WallLayer("polyethylene", 10.0),
                                  WallLayer("aluminium", 5.0)])   # poly 9.4 / 22.9
        with self._patched():
            self.assertEqual(dosimetry._spe_kernel_material(spec), "aluminium")

    def test_suit_folds_on_eva_kernel(self):
        spec = eva_suit_spec()
        with self._patched():
            self.assertEqual(dosimetry._spe_kernel_material(spec), "evasuit")
            a = dosimetry.assess_spe(_FakeRun(spec), self.scn)
            self.assertEqual(a.kernel_material, "evasuit")
            self.assertFalse(a.material_indicative)

    def test_wall_less_stub_uses_al(self):
        # a bare areal-density stand-in (no wall list) must not crash the dispatch
        class Stub:
            shape = "dome"

            def areal_density_gcm2(self):
                return 1.0
        with self._patched():
            self.assertEqual(dosimetry._spe_kernel_material(Stub()), "aluminium")

    def test_default_loader_still_al(self):
        K = dosimetry._load_spe_depth_kernel()
        self.assertEqual(K["meta"]["material"], "aluminium")
        self.assertEqual(dosimetry.spe_kernel_depth_range(), (0.0, 200.0))


if __name__ == "__main__":
    unittest.main()
