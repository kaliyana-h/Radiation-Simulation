"""paper/validation_suite: verdict/drift logic, row builders, resume, specs."""
import argparse
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from paper import validation_suite as V  # noqa: E402


class JudgeDrift(unittest.TestCase):
    def test_z_verdicts(self):
        self.assertEqual(V.judge(10.2, 0.0, 10.2, 1.1)[0], "PASS")
        self.assertEqual(V.judge(10.2 - 2.5 * 1.1, 0.0, 10.2, 1.1)[0], "WARN")
        self.assertEqual(V.judge(10.2 - 3.5 * 1.1, 0.0, 10.2, 1.1)[0], "FAIL")

    def test_band_with_sigma_slack(self):
        self.assertEqual(V.judge(0.25, None, 0.296, band=(0.8, 1.25))[0], "PASS")
        self.assertEqual(V.judge(0.20, None, 0.296, band=(0.8, 1.25))[0], "FAIL")
        # 2-sigma slack rescues a value just outside
        self.assertEqual(V.judge(0.232, 0.004, 0.296, band=(0.8, 1.25))[0], "PASS")
        self.assertEqual(V.judge(0.20, None, 0.296, band=(0.8, 1.25), soft=True)[0], "WARN")

    def test_not_run_and_info(self):
        self.assertEqual(V.judge(None, None, 1.0)[0], "NOT RUN")
        self.assertEqual(V.judge(1.0, None, None)[0], "info")

    def test_drift(self):
        self.assertTrue(V.drift(207.9, 0.03 * 207.9, 207.9, 0.03)[0] == "stable")
        self.assertEqual(V.drift(250.0, 0.03 * 250, 207.9, 0.03)[0], "DRIFT")
        self.assertEqual(V.drift(184.3, None, 184.3, None)[0], "same")
        self.assertEqual(V.drift(186.0, None, 184.3, None)[0], "CHANGED")

    def test_known_relabels(self):
        r = V.finish(V.Row("lnd.si_charged", "lnd", "q", 6.0, ref=10.2, ref_sigma=1.1),
                     V.BASELINES)
        self.assertTrue(r.verdict.startswith("KNOWN-"))
        r = V.finish(V.Row("lnd.si_charged", "lnd", "q", 10.0, ref=10.2, ref_sigma=1.1),
                     V.BASELINES)
        self.assertEqual(r.verdict, "PASS")


class Rows(unittest.TestCase):
    def _phi(self, E, rel=0.03):
        return {"E_msv_yr": E, "D_mgy_day": 0.25, "qbar": 2.29, "rel_err": rel,
                "eq_rel_err": rel, "git": "abc"}

    def test_phi54_rows_and_swing(self):
        rows = V.rows_phi54({400.0: self._phi(207.9), 650.0: self._phi(159.6),
                             1100.0: self._phi(107.7)})
        keys = [r.key for r in rows]
        for k in ("phi54.D400", "phi54.Q400", "phi54.E400", "phi54.E650",
                  "phi54.E1100", "phi54.swing"):
            self.assertIn(k, keys)
        sw = next(r for r in rows if r.key == "phi54.swing")
        self.assertAlmostEqual(sw.value, 207.9 / 107.7)
        self.assertAlmostEqual(sw.sigma, sw.value * math.hypot(0.03, 0.03))
        self.assertEqual(V.finish(sw, V.BASELINES).verdict, "PASS")      # 1.93 in band
        sw.value, sw.sigma = 2.6, 0.01
        self.assertEqual(V.finish(sw, V.BASELINES).verdict, "WARN")      # soft band

    def test_mc_qbar_rows_carry_sigma(self):
        # MC Q-bar drift is judged by z, not the 0.5% deterministic-fold threshold
        rows = {r.key: V.finish(r, V.BASELINES) for r in V.rows_phi54(
            {400.0: dict(self._phi(211.6, 0.024), qbar=2.339)})}
        self.assertTrue(rows["phi54.Q400"].drift.startswith("stable"))
        raw = {"si_charged_ugy_h": 8.93, "si_charged_rel_err": 0.018,
               "si_doseeq_charged_usv_h": 8.93 * 3.663, "si_doseeq_charged_rel_err": 0.03}
        q = next(V.finish(r, V.BASELINES) for r in V.rows_lnd(raw) if r.key == "lnd.q_charged")
        self.assertTrue(q.drift.startswith("stable"))

    def test_phi54_partial(self):
        rows = V.rows_phi54({650.0: self._phi(159.6)})
        self.assertEqual([r.key for r in rows], ["phi54.E650"])

    def test_lnd_rows(self):
        raw = {"si_charged_ugy_h": 8.48, "si_charged_rel_err": 0.03,
               "si_doseeq_charged_usv_h": 8.48 * 3.8, "si_neutral_ugy_h": 0.9}
        rows = {r.key: V.finish(r, V.BASELINES) for r in V.rows_lnd(raw)}
        self.assertAlmostEqual(rows["lnd.q_charged"].value, 3.8)
        self.assertEqual(rows["lnd.q_charged"].verdict, "PASS")
        self.assertIn(rows["lnd.si_charged"].verdict, ("PASS", "KNOWN-WARN"))
        self.assertEqual(rows["lnd.si_neutral"].verdict, "info")

    def test_buried_rows_and_baseline_lambda(self):
        raws = {g: {"skin_msv": V._buried_ref(g)[0], "skin_eq_rel": 0.02}
                for g in (55.6, 150.0, 500.0)}
        rows = V.rows_buried(raws)
        base = V.buried_baselines(list(raws))
        lam = next(r for r in rows if r.key.startswith("buried.lambda"))
        self.assertIn(lam.key, base)
        self.assertAlmostEqual(lam.value, base[lam.key][0])
        self.assertAlmostEqual(lam.value, (500 - 55.6) / math.log(
            V._buried_ref(55.6)[0] / V._buried_ref(500.0)[0]))
        for r in rows:
            self.assertTrue(V.finish(r, base).drift.startswith("stable"))

    def test_crater_rows(self):
        raw = {"points": [{"wall_gcm2": 0.0, "qbar_waterpoint_native": 5.01},
                          {"wall_gcm2": 20.0, "qbar_waterpoint_native": 2.55}]}
        rows = {r.key: V.finish(r, V.BASELINES) for r in V.rows_crater(raw)}
        self.assertEqual(rows["crater.q0"].verdict, "PASS")             # 0.89x in band
        self.assertEqual(rows["crater.q20"].verdict, "KNOWN-FAIL")      # documented
        self.assertTrue(rows["crater.q20"].drift.startswith("same"))


class Specs(unittest.TestCase):
    def test_phi54_spec_matches_phi_sweep(self):
        # paper/phi_sweep.run_mc builds the same 3 m dome, 20 cm Al (54 g/cm2) inline
        a = V.phi54_spec()
        self.assertAlmostEqual(a.areal_density_gcm2(), 54.0, places=1)
        self.assertEqual((a.shape, a.inner_radius_cm, a.regolith_site), ("dome", 300.0, "mare"))
        src = (_REPO / "paper" / "phi_sweep.py").read_text()
        self.assertIn('name="phi_sweep_ref"', src)
        self.assertIn("thickness_cm=20.0", src)

    def test_spe_dome(self):
        s = V.spe_dome_spec()
        self.assertEqual((s.inner_radius_cm, s.walls[0].thickness_cm), (250.0, 20.0))

    def test_production_bias_matches_gui_default(self):
        from lunarsim import jobs
        ns = argparse.Namespace(source="production")
        self.assertEqual(V._bias(V.phi54_spec(), ns), jobs.default_source_bias(V.phi54_spec()))
        self.assertIsNone(V._bias(V.phi54_spec(), argparse.Namespace(source="plain")))


class XCheck(unittest.TestCase):
    def test_like_target_rows(self):
        k = {"Q50skin": 2.02, "Q50sphere": 1.875}
        f = {"git": "g", "qbar": 2.30, "eq_rel_err": 0.016,
             "qbar_phantom": 1.907, "phantom_eq_rel_err": 0.069}
        rows = {r.key: V.finish(r, {}) for r in V.rows_xcheck(k, f)}
        self.assertEqual(rows["xcheck.q_sphere"].verdict, "PASS")
        self.assertTrue(rows["xcheck.q_skin"].verdict.startswith("KNOWN-"))
        self.assertIn("0.878x", rows["xcheck.q_skin"].compare)

    def test_old_steps_degrade(self):
        self.assertEqual(V.rows_xcheck(None, {"qbar": 2.3}), [])
        old_flood = {"qbar": 2.30, "eq_rel_err": 0.016}        # pre-2026-12-07 phi54
        self.assertEqual([r.key for r in V.rows_xcheck({"Q50skin": 2.02,
                          "Q50sphere": 1.875}, old_flood)], ["xcheck.q_skin"])
        self.assertEqual(V.rows_xcheck({"Q50": 1.81}, old_flood), [])  # old kernel.json
        self.assertEqual([r.key for r in V.rows_kernel(
            {"E19": 1, "D50": 0.25, "Q50": 1.81})], ["kernel.E19", "kernel.D50", "kernel.Q50"])

    def test_kernel_step_records_targets(self):
        raw = V.step_kernel(argparse.Namespace())
        self.assertAlmostEqual(raw["Q50"], 1.8111, places=3)
        self.assertGreater(raw["Q50skin"], raw["Q50sphere"])
        self.assertGreater(raw["Q50sphere"], raw["Q50"])


class RunResume(unittest.TestCase):
    def test_run_writes_resumes_and_reports(self):
        calls = []

        def fake(name, raw):
            def f(args):
                calls.append(name)
                return raw
            return f
        kernel = {"git": "g1", "E19": 176.5, "D19": 0.3, "Q19": 2.0,
                  "E50": 150.0, "D50": 0.25, "Q50": 1.81}
        spe = {"git": "g1", "bfo_mgy_eq": 39.2, "skin_msv": 55.4, "bfo_rel": 0.21,
               "effective_msv": 45.3}
        fakes = [V.Step("kernel", "kernel", True, "", fake("kernel", kernel)),
                 V.Step("spe", "spe", True, "", fake("spe", spe))]
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(V, "steps", lambda a: fakes), \
                mock.patch.object(V, "stamp", lambda extra=None: {"provenance": {}}), \
                mock.patch("builtins.print"):
            V.main(["run", "--fast", "--out", d])
            V.main(["run", "--fast", "--out", d])            # resume: nothing reruns
            self.assertEqual(calls, ["kernel", "spe"])
            self.assertTrue((Path(d) / "table.csv").exists())
            rows = V.report(Path(d), quiet=True)
            e19 = next(r for r in rows if r.key == "kernel.E19")
            self.assertTrue(e19.drift.startswith("same"))
            # --against itself: zero drift everywhere
            rows = V.report(Path(d), against=Path(d), quiet=True)
            self.assertTrue(all(r.drift.startswith(("same", "")) for r in rows))
            self.assertEqual(json.loads((Path(d) / "kernel.json").read_text())["raw"], kernel)

    def test_steps_filtering(self):
        ns = argparse.Namespace(only=None, fast=True, crater_dir=None,
                                buried_depths=[55.6, 500.0])
        self.assertEqual([s.name for s in V.steps(ns)], ["kernel", "spe", "phi_field"])
        ns.fast, ns.only = False, ["buried"]
        self.assertEqual([s.name for s in V.steps(ns)], ["buried_55.6", "buried_500"])


class BuriedPool(unittest.TestCase):
    def test_pooled_mean_and_seed_band(self):
        m, rel, lab = V._buried_ref(150.0)
        self.assertAlmostEqual(m, (108.9 + 102.5 + 101.4) / 3)
        self.assertGreater(rel, 0.035)          # seed sd ~3.9%, not the 2% floor
        self.assertIn("seed mean", lab)
        # unpooled depth keeps the seed-0 value with the 2% band
        self.assertEqual(V._buried_ref(100.0), (128.1, 0.02, "buried_depth_series seed 0"))


if __name__ == "__main__":
    unittest.main()
