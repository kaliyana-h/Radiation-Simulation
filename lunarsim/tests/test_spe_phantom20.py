"""20 cm water-phantom SPE kernel harness (paper/spe_depth_kernel.py --phantom r20).

No TOPAS. Checks: the r20 shells tile [0, 20] and keep the production depths for
skin/mid/deep; the ICRP organ placement and weights; mean-shielding closed form;
r20 param files and run names; geometry fits the world at 200 g/cm2; a full
emit/collect/threshold/merge round trip on fake outputs; r15 refuses r20 batches;
the compare fold works on an r20-shaped kernel; the default r15 path is unchanged."""
import contextlib
import copy
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from lunarsim.kernel_gen import config

_REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "spe_depth_kernel_p20", _REPO / "paper" / "spe_depth_kernel.py")
sdk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sdk)

SHIPPED = _REPO / "lunarsim" / "data" / "spe_proton_kernel_depth.json"


def _reset():
    sdk.set_material("aluminium")
    sdk.set_phantom("r15")


def _fake_outputs(out, man):
    for r in man["runs"]:
        d = out / "runs" / r["name"]
        for o, *_ in sdk.SHELLS:
            for q in sdk.QUANTS:
                v = (1e-9 * (1 + r.get("node", 0)) * (1.01 if r["seed"] % 2 else 0.99)
                     * sdk.phi_ff(r["wall_gcm2"]))
                (d / f"{sdk.csv_name(o, q)}.csv").write_text(f"# x\n{v!r}\n")


class Shells(unittest.TestCase):
    def tearDown(self):
        _reset()

    def test_tiling_and_depths(self):
        sdk.set_phantom("r20")
        self.assertEqual(sdk.PHANTOM_R_CM, 20.0)
        lo = 0.0
        for _n, a, b in sorted(sdk.SHELLS, key=lambda t: t[1]):
            self.assertAlmostEqual(a, lo)
            lo = b
        self.assertAlmostEqual(lo, 20.0)
        # depth-defined headline shells keep the production depths
        r15 = {n: (config.PHANTOM_R_CM - b, config.PHANTOM_R_CM - a)
               for n, a, b in config.SHELLS}
        r20 = {n: (20.0 - b, 20.0 - a) for n, a, b in sdk.SHELLS}
        for n in ("skin", "mid", "deep"):
            self.assertAlmostEqual(r20[n][0], r15[n][0], msg=n)
            self.assertAlmostEqual(r20[n][1], r15[n][1], msg=n)
        a, b = r20["mid"]                       # BFO shell covers 5 cm depth
        self.assertLessEqual(a, 5.0)
        self.assertGreaterEqual(b, 5.0)

    def test_bad_name(self):
        with self.assertRaises(SystemExit):
            sdk.set_phantom("r99")

    def test_xbar_closed_form(self):
        self.assertAlmostEqual(sdk.xbar_point(0.0, 20.0), 20.0)
        self.assertAlmostEqual(sdk.xbar_point(20.0, 20.0), 10.0)
        self.assertAlmostEqual(sdk.xbar_point(1e-6, 20.0), 20.0, places=4)
        self.assertAlmostEqual(sdk.xbar_point(20.0 - 1e-9, 20.0), 10.0, places=4)
        # brute-force chord average at r = 12
        r, R, n = 12.0, 20.0, 20000
        s = 0.0
        for k in range(n):
            mu = -1 + (k + 0.5) * 2 / n
            s += r * mu + math.sqrt(r * r * mu * mu + R * R - r * r)
        self.assertAlmostEqual(sdk.xbar_point(r, R), s / n, places=3)
        xs = [sdk.xbar_shell(a, b, 20.0) for _n, a, b in sorted(sdk.SHELLS_R20,
                                                               key=lambda t: t[1])]
        self.assertEqual(xs, sorted(xs, reverse=True))

    def test_organ_weights(self):
        sdk.set_phantom("r20")
        org = sdk.phantom_organs()
        names = [n for n, _ in org]
        self.assertEqual(sorted(names), sorted(n for n, _, _ in sdk.SHELLS))
        self.assertAlmostEqual(sum(w for _, w in org), 1.0, places=5)
        for n in ("skin", "mid", "deep"):
            self.assertIn(n, names)
        wt = sum(v[0] for v in sdk.ICRP_ORGANS.values())
        self.assertAlmostEqual(wt, 1.0, places=6)
        # every ICRP organ lands in a shell whose mean shielding is within 1.5 g/cm2
        for o, (_sh, _w, x, xs) in sdk.organ_assignment().items():
            self.assertLess(abs(x - xs), 1.5, o)
        # weighted mean shielding near ICRP (15.3), well above the r15 phantom (~13)
        xs = {n: sdk.xbar_shell(a, b, 20.0) for n, a, b in sdk.SHELLS}
        self.assertLess(abs(sum(w * xs[n] for n, w in org) - 15.3), 1.0)
        meta = sdk.phantom_meta()
        self.assertEqual(meta["name"], "r20")
        self.assertEqual(len(meta["shells"]), len(sdk.SHELLS))

    def test_r15_weights_are_production(self):
        self.assertEqual(sdk.phantom_organs(),
                         [tuple(o) for o in config.organs_from_reference()])


class Params(unittest.TestCase):
    def tearDown(self):
        _reset()

    def test_r15_names_and_dest_unchanged(self):
        self.assertEqual(sdk.DEST.name, "spe_proton_kernel_depth.json")
        self.assertEqual(sdk.run_name(50.0, 3, 1), "spe_aluminium_w50_n3_s1")
        t = sdk.build_param_file(2.0, 100.0, 1)
        self.assertIn(f"d:Ge/Wall/RMin     = {config.PHANTOM_R_CM:.4f} cm", t)
        self.assertNotIn("phantom", t)

    def test_r20_params(self):
        sdk.set_phantom("r20")
        self.assertEqual(sdk.DEST.name, "spe_proton_kernel_depth_p20_candidate.json")
        self.assertEqual(sdk.run_name(50.0, 3, 1), "spe_aluminium_p20_w50_n3_s1")
        self.assertIn("_p20_", sdk.topup_run_name(50.0, 30.0, 1))
        self.assertEqual(sdk.THRESH_WATER_GCM2, 40.0)
        t = sdk.build_param_file(200.0, 300.0, 1)
        self.assertIn("d:Ge/Wall/RMin     = 20.0000 cm", t)
        for n, a, b in sdk.SHELLS:
            self.assertIn(f"d:Ge/Shell_{n}/RMax     = {b:.4f} cm", t)
        self.assertIn("phantom r20", t)

    def test_geometry_fits_world(self):
        sdk.set_phantom("r20")
        for d in sdk.DEPTHS_GCM2:
            self.assertLess(sdk.shell_outer_cm(d), config.BEAM_RADIUS_CM)
            self.assertLess(math.hypot(config.BEAM_RADIUS_CM, sdk.spot_cm(d)), 250.0)
            self.assertGreaterEqual(sdk.spot_cm(d), sdk.shell_outer_cm(d))

    def test_set_phantom_after_material(self):
        sdk.set_material("polyethylene")
        sdk.set_phantom("r20")
        self.assertTrue(sdk.DEST.name.endswith("_poly_p20_candidate.json"))


class RoundTrip(unittest.TestCase):
    def tearDown(self):
        _reset()

    def test_emit_collect_threshold_merge(self):
        sdk.set_phantom("r20")
        with tempfile.TemporaryDirectory() as td, \
                contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            base, thr, dest = td / "base", td / "thr", td / "k.json"
            sdk.emit(base, depths=[0.0, 2.0], seeds=2)
            man = json.loads((base / "manifest.json").read_text())
            self.assertEqual(man["phantom"], "r20")
            _fake_outputs(base, man)
            K = sdk.collect(base, dest)
            self.assertEqual(K["meta"]["phantom"]["name"], "r20")
            self.assertEqual([n for n, _ in K["meta"]["organs"]],
                             [n for n, _, _ in sdk.SHELLS])
            self.assertIn("d14", K["H"]["points"][0]["R"])
            plan = sdk.threshold_plan(depths=[2.0], seeds=2)
            self.assertGreater(sdk.topup_emit(thr, dest, plan, hist0=sdk.HIST0), 0)
            _fake_outputs(thr, json.loads((thr / "manifest.json").read_text()))
            M = sdk.topup_merge(dest, thr, dest)
            self.assertEqual(M["meta"]["phantom"]["name"], "r20")
            # an r15 harness refuses the r20 batch and the r20 kernel
            sdk.set_phantom("r15")
            with self.assertRaises(SystemExit):
                sdk.collect(base, td / "x.json")
            with self.assertRaises(SystemExit):
                sdk.topup_emit(td / "t2", dest, {2.0: [(30.0, 1, 2)]})


@unittest.skipUnless(SHIPPED.exists(), "shipped SPE kernel absent")
class Compare(unittest.TestCase):
    def tearDown(self):
        _reset()

    def test_self_compare_is_one(self):
        with contextlib.redirect_stdout(io.StringIO()):
            out = sdk.compare_phantoms(SHIPPED, SHIPPED, ["aug1972"], [0.0, 2.0, 50.0])
        for row in out["aug1972"]:
            self.assertAlmostEqual(row["E_ratio"], 1.0)
            self.assertAlmostEqual(row["skin_D"][0], 1.0)
            self.assertAlmostEqual(row["mid_D"][0], 1.0)
        self.assertIsNone(out["aug1972"][0]["pred"])

    def test_fold_on_r20_shaped_kernel(self):
        """A kernel with the r20 shell list (incl. d14/d11) and its own weights folds;
        reweighting only deep->core-like shells changes E, not skin or BFO."""
        K = json.loads(SHIPPED.read_text())
        K2 = copy.deepcopy(K)
        for p in K2["H"]["points"]:
            for key in ("R", "Rsem"):
                for extra in ("d14", "d11"):
                    p[key][extra] = copy.deepcopy(p[key]["core"])
        sdk.set_phantom("r20")
        K2["meta"]["organs"] = [list(o) for o in sdk.phantom_organs()]
        K2["meta"]["phantom"] = {"name": "r20"}
        a = sdk._fold_E(K, "feb1956", 5.0)
        b = sdk._fold_E(K2, "feb1956", 5.0)
        self.assertAlmostEqual(a["skin"]["D"][0], b["skin"]["D"][0])
        self.assertAlmostEqual(a["mid"]["D"][0], b["mid"]["D"][0])
        self.assertIn("d14", b)
        self.assertGreater(b["E"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
