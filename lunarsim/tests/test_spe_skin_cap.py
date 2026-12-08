"""Sky-facing skin tally harness (paper/spe_skin_cap.py). No TOPAS.

Checks: sub-volumes tile the production skin shell in r and theta; mass weights sum
to the shell; the cap sits on +Z (the ring-source side); param text replaces
Shell_skin with STheta/DTheta sub-volumes and keeps the other shells; uniform fake
dose gives every ratio = 1; a sky-biased fake gives cap > 1 with a finite
jackknife; emit/collect/analyse round trip; spe_depth_kernel defaults untouched."""
import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from lunarsim.kernel_gen import config, templates

_REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("spe_skin_cap_t",
                                               _REPO / "paper" / "spe_skin_cap.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)
sdk = sc.sdk


class Geometry(unittest.TestCase):
    def test_tiling(self):
        r_in, r_out = sc.skin_shell()
        sv = sc.subvolumes()
        self.assertEqual(len(sv), len(sc.LAYERS) * len(sc.ZENITH_BANDS))
        tot = sum(sc.mass(a, b, t0, t1) for _n, a, b, t0, t1 in sv)
        self.assertAlmostEqual(tot, 4 * math.pi / 3 * (r_out ** 3 - r_in ** 3), places=6)
        self.assertAlmostEqual(sc.ZENITH_BANDS[0][0], 0.0)
        self.assertAlmostEqual(sc.ZENITH_BANDS[-1][1], 180.0)
        for (_, b), (a, _) in zip(sc.ZENITH_BANDS, sc.ZENITH_BANDS[1:]):
            self.assertAlmostEqual(a, b)
        for (_, _, b), (_, a, _) in zip(sc.LAYERS, sc.LAYERS[1:]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(len({n for n, *_ in sv}), len(sv))

    def test_sources_on_plus_z(self):
        # the cap (theta from +Z) must face the kernel's upper-hemisphere sources
        for _phi, theta in templates._ring_directions():
            self.assertLess(theta, 90.0 + 1e-9)


class Params(unittest.TestCase):
    def test_skin_replaced(self):
        t = sc.build_param_file("aluminium", 5.0, 100.0, 1)
        self.assertNotIn("Ge/Shell_skin/", t)
        for n, a, b, t0, t1 in sc.subvolumes():
            self.assertIn(f"d:Ge/Shell_{n}/STheta   = {t0:.4f} deg", t)
            self.assertIn(f"d:Ge/Shell_{n}/DTheta   = {t1 - t0:.4f} deg", t)
            self.assertIn(f'OutputFile = "{n}_D"', t)
        for n, *_ in config.SHELLS:
            if n != "skin":
                self.assertIn(f"Ge/Shell_{n}/RMin", t)
        self.assertIn("d:Ge/Wall/RMin", t)
        # module state restored
        self.assertEqual(sdk.MATERIAL, "aluminium")
        self.assertIn("skin", [s[0] for s in sdk.SHELLS])

    def test_eva_material(self):
        t = sc.build_param_file("evasuit", 0.25, 100.0, 1)
        self.assertIn("evasuit", t)
        self.assertEqual(sdk.MATERIAL, "aluminium")

    def test_depth_kernel_default_unchanged(self):
        t = sdk.build_param_file(5.0, 100.0, 1)
        self.assertIn('Ge/Shell_skin/Type', t)
        self.assertNotIn("STheta", t)
        self.assertEqual(sdk.run_name(5.0, 3, 1), "spe_aluminium_w5_n3_s1")


def _fake(out, man, bias):
    for r in man["runs"]:
        d = out / "runs" / r["name"]
        phi = sdk.phi_ff(r["wall_gcm2"], material=r["material"])
        noise = 1.02 if r["seed"] % 2 else 0.98
        for v in sc.volumes():
            f = bias(v)
            for q in sdk.QUANTS:
                val = 1e-9 * (1 + r["node"]) * f * noise * phi
                (d / f"{sdk.csv_name(v, q)}.csv").write_text(f"# x\n{val!r}\n")


class RoundTrip(unittest.TestCase):
    def _run(self, bias):
        with tempfile.TemporaryDirectory() as td, \
                contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            pts = [("aluminium", 5.0), ("evasuit", 0.25)]
            sc.emit(td / "b", points=pts, nodes=sdk.NODES_MEV, seeds=3)
            man = json.loads((td / "b" / "manifest.json").read_text())
            self.assertEqual(len(man["runs"]), 2 * len(sdk.NODES_MEV) * 3)
            _fake(td / "b", man, bias)
            K = sc.collect(td / "b", td / "k.json")
            return sc.analyse(K, events=("aug1972",))["aug1972"]

    def test_uniform_is_one(self):
        rows = self._run(lambda v: 1.0)
        for r in rows:
            for key in ("cap", "basal_cap", "z0", "z3"):
                self.assertAlmostEqual(r["D"][key], 1.0, places=9)
                self.assertLess(r["err"]["D"][key], 1e-9)
            self.assertGreater(r["D"]["avg"], 0.0)

    def test_sky_bias(self):
        rows = self._run(lambda v: 3.0 if v.endswith("_z0") else 1.0)
        for r in rows:
            self.assertGreater(r["D"]["cap"], 2.0)
            self.assertGreater(r["D"]["z0"], r["D"]["z1"])
            self.assertTrue(math.isfinite(r["err"]["D"]["cap"]))

    def test_missing_output_fails(self):
        with tempfile.TemporaryDirectory() as td, \
                contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            sc.emit(td / "b", points=[("aluminium", 0.0)], nodes=sdk.NODES_MEV[:2], seeds=1)
            with self.assertRaises(SystemExit):
                sc.collect(td / "b", td / "k.json")


if __name__ == "__main__":
    unittest.main()
