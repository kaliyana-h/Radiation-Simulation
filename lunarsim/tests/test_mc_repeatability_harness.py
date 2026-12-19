"""paper/mc_repeatability.py: seed-scatter statistics, physics-list swap, resume, report."""
import csv
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

_PAPER = Path(__file__).resolve().parents[2] / "paper"
if str(_PAPER) not in sys.path:
    sys.path.insert(0, str(_PAPER))


class McRepeatabilityHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mc_repeatability as m
        cls.m = m

    def test_chi2_sf_known_values(self):
        for x in (0.5, 2.0, 7.0):                       # k=2: exp(-x/2)
            self.assertAlmostEqual(self.m.chi2_sf(x, 2), math.exp(-x / 2), places=10)
        self.assertAlmostEqual(self.m.chi2_sf(3.841459, 1), 0.05, places=5)
        self.assertAlmostEqual(self.m.chi2_sf(11.0705, 5), 0.05, places=4)
        self.assertAlmostEqual(self.m.chi2_sf(30.0, 5), 1.47e-5, delta=1e-6)
        self.assertEqual(self.m.chi2_sf(0.0, 3), 1.0)

    def test_scatter_honest_errors_give_ratio_near_one(self):
        rng = random.Random(1)
        vals = [100.0 * (1 + 0.03 * rng.gauss(0, 1)) for _ in range(4000)]
        s = self.m.scatter(vals, [0.03] * len(vals))
        self.assertAlmostEqual(s["sd_ratio"], 1.0, delta=0.05)
        self.assertAlmostEqual(s["chi2_dof"], 1.0, delta=0.07)
        self.assertEqual(s["birge"], max(1.0, math.sqrt(s["chi2_dof"])))

    def test_scatter_understated_errors_flagged(self):
        rng = random.Random(2)
        vals = [100.0 * (1 + 0.06 * rng.gauss(0, 1)) for _ in range(2000)]
        s = self.m.scatter(vals, [0.03] * len(vals))     # bars half the true scatter
        self.assertAlmostEqual(s["sd_ratio"], 2.0, delta=0.15)
        self.assertGreater(s["birge"], 1.8)
        self.assertLess(s["p"], 1e-6)

    def test_scatter_single_sample(self):
        s = self.m.scatter([5.0], [0.1])
        self.assertEqual(s["n"], 1)
        self.assertEqual(s["birge"], 1.0)
        self.assertTrue(math.isnan(s["chi2_dof"]))

    def test_physics_list_swaps_param_line_and_restores(self):
        import orbit_flood_check as ofc
        from lunarsim import bridge
        spec = ofc.designs()["al54"]
        tier = ofc.arm_tier("full", "surface", 0.0)
        prod = bridge.PHYSICS
        for key, name in self.m.PHYSICS_LISTS.items():
            with self.m.physics_list(name):
                txt = bridge.build_parameter_file(spec, tier, "s.txt", "e.txt")
            lines = [l for l in txt.splitlines() if l.startswith("s:Ph/Default/Type")]
            self.assertEqual(lines, [f's:Ph/Default/Type = "{name}"'], key)
            self.assertEqual(bridge.PHYSICS, prod)
        with self.assertRaises(RuntimeError):
            with self.m.physics_list("QGSP_BIC_HP"):
                raise RuntimeError("boom")
        self.assertEqual(bridge.PHYSICS, prod)
        self.assertEqual(self.m.PHYSICS_LISTS[self.m.REFERENCE], prod)

    def test_seed_offsets_clear_of_earlier_studies(self):
        offs = self.m.seed_offsets(6)
        self.assertEqual(offs, [10000 + 1000 * k for k in range(6)])
        self.assertTrue(all(o > 3000 for o in offs))
        self.assertEqual(self.m.seed_offsets(2, start=6), [16000, 17000])

    def _row(self, d, ph, so, ph_msv, rel=0.03, rounds=6, tier="full"):
        return {"design": d, "physics": ph, "physics_list": self.m.PHYSICS_LISTS[ph],
                "areal_gcm2": 54.0, "tier": tier, "rounds": rounds, "wall_s": 100.0,
                "total_primaries": 1, "phantom_msv": ph_msv, "phantom_rel": rel,
                "phantom_eq_rel": rel, "skin_msv": ph_msv * 1.1, "skin_rel": rel,
                "skin_eq_rel": rel, "phantom_mgy_d": ph_msv / 600, "skin_mgy_d": ph_msv / 550,
                "fluence_out": 1.0, "fluence_in": 1.0, "seed_offset": so,
                "provenance": "", "utc": "", "phantom_species": ""}

    def test_plan_skips_done_rows_and_report_pairs_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.csv"
            for k, so in enumerate(self.m.seed_offsets(3)):
                self.m.append_row(path, self._row("al54", "ftfp", so, 150.0 + k))
                self.m.append_row(path, self._row("al54", "qgsp", so, 165.0 + k))
            # an ftfp row at a different rounds count must not count as done
            self.m.append_row(path, self._row("al54", "ftfp", 13000, 150.0, rounds=12))

            class A:
                pass
            a = A()
            a.csv, a.tier, a.rounds, a.designs = path, "full", 6, ["al54"]
            a.physics, a.seeds, a.seed_start = ["ftfp", "qgsp"], 4, 0
            todo = self.m.plan(a)
            self.assertEqual(todo, [("al54", "ftfp", 13000), ("al54", "qgsp", 13000)])

            res = self.m.report(path)
            q, eq, eqi = res[("al54", "qgsp", "phantom E", "ratio")]
            self.assertAlmostEqual(q, 166.0 / 151.0, delta=0.002)
            self.assertGreater(eq, 0.0)
            self.assertGreaterEqual(eqi, eq)
            rb = res[("al54", "qgsp", "phantom E", "robust")]
            self.assertAlmostEqual(rb["plain"], 166.0 / 151.0, delta=1e-9)

    def test_robust_ratios_on_pc_physics_ab_2026_12_19(self):
        """The PC per-seed phantom E: weighted QGSP reads ~0.72, plain/paired ~0.86/0.88."""
        ftfp = [186.57, 218.35, 182.39, 163.51, 159.27, 155.05]
        qgsp = [138.49, 128.87, 159.55, 190.59, 193.10, 108.73]
        rb = self.m.robust_ratios(qgsp, ftfp)
        self.assertAlmostEqual(rb["plain"], 0.863, delta=0.002)
        self.assertAlmostEqual(rb["plain_err"], 0.091, delta=0.002)
        self.assertAlmostEqual(rb["paired"], 0.881, delta=0.002)
        self.assertAlmostEqual(rb["paired_err"], 0.104, delta=0.002)
        one = self.m.robust_ratios([2.0], [4.0])
        self.assertEqual(one["plain"], 0.5)
        self.assertTrue(math.isnan(one["paired_err"]))

    def test_report_tolerates_one_batch_rows_with_blank_errors(self):
        # the 1-round smoke run writes blank rel_err cells (no batch scatter)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.csv"
            for ph, v in (("qgsp", 179.2), ("shielding", 84.2)):
                row = self._row("al54", ph, 10000, v, rounds=1, tier="quick")
                for k in ("phantom_rel", "skin_rel", "phantom_eq_rel", "skin_eq_rel"):
                    row[k] = ""
                self.m.append_row(path, row)
            res = self.m.report(path)
            s = res[("al54", "shielding", "phantom E")]
            self.assertAlmostEqual(s["mean"], 84.2)
            self.assertTrue(math.isnan(s["chi2_dof"]))

    def test_csv_header_has_physics_columns(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.csv"
            self.m.append_row(path, self._row("al19", "shielding", 10000, 200.0))
            with path.open() as f:
                r = next(csv.DictReader(f))
            self.assertEqual(r["physics_list"], "Shielding")
            self.assertEqual(r["seed_offset"], "10000")


if __name__ == "__main__":
    unittest.main()
