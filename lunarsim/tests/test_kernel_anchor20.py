"""paper/kernel_anchor20: emit layout, manifest guard, anchor insertion, fold closure."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from lunarsim.kernel_gen import config  # noqa: E402
from paper import kernel_anchor20 as A  # noqa: E402

# the harness inserted its anchor into the pre-promotion kernel (promoted 2026-12-08,
# kept as _pre20.json); the shipped file now already carries the 20 point.
PRE20 = A.SHIPPED.with_name("gcr_thinwall_kernel_perelem_pre20.json")
SHIPPED = json.loads(PRE20.read_text())


def _n_runs(comp, seeds):
    return sum(len(s["nodes_pernuc_mev"]) for s in config.species_for(comp).values()) * seeds


def _fake_built(depth, scale_from=(10.0, 50.0)):
    """A collected point whose R is the log-midpoint of the shipped 10 and 50
    anchors, split into base/tail the way _collect_point returns them."""
    lo, hi = (next(p for p in SHIPPED["points"] if p["wall_gcm2"] == w) for w in scale_from)
    nb = {n: len(s["nodes_pernuc_mev"]) for n, s in
          config.species_for(A.BASE_COMPOSITION).items()}
    base, tail = {}, {}
    for name, s in hi["species"].items():
        R = {o: {q: [(a * b) ** 0.5 if a > 0 and b > 0 else 0.5 * (a + b)
                     for a, b in zip(lo["species"][name]["R"][o][q], s["R"][o][q])]
                 for q in ("D", "I")} for o in s["R"]}
        Rsem = {o: {q: [0.01 * v for v in R[o][q]] for q in ("D", "I")} for o in R}
        k = nb[name]
        cut = lambda d: {o: {q: v[q][:k] for q in v} for o, v in d.items()}  # noqa: E731
        rest = lambda d: {o: {q: v[q][k:] for q in v} for o, v in d.items()}  # noqa: E731
        base[name] = {"nodes_pernuc_mev": s["nodes_pernuc_mev"][:k], "R": cut(R),
                      "Rsem": cut(Rsem)}
        tail[name] = {"nodes_pernuc_mev": s["nodes_pernuc_mev"][k:], "R": rest(R),
                      "Rsem": rest(Rsem)}
    return {"depth": depth, "base": {"species": base}, "tail": {"species": tail},
            "seeds_base": 16, "seeds_tail": 8}


class Emit(unittest.TestCase):
    def test_layout_counts_and_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with redirect_stdout(io.StringIO()):
                n = A.emit(out, 20.0, base_seeds=2, tail_seeds=1)
            self.assertEqual(n["base"], _n_runs(A.BASE_COMPOSITION, 2))
            self.assertEqual(n["tail"], _n_runs(A.TAIL_COMPOSITION, 1))
            for part, comp in A.PARTS.items():
                m = A._check_manifest(out / part, comp)
                self.assertEqual(m["grid_gcm2"], [20.0])
                self.assertAlmostEqual(m["phi_ff_cm2"], A.phi_ff())
                self.assertTrue((out / part / "run_all.sh").exists())
                self.assertEqual(len(A._count_missing(out / part, comp, 20.0,
                                                      m["seeds"])), n[part])
            self.assertTrue((out / "run_all.sh").exists())
            txt = next((out / "base" / "runs").iterdir()).joinpath("run.txt").read_text()
            self.assertIn("beam_spot=45 cm", txt)
            self.assertIn("hist17", txt)
            self.assertIn("RMax     = 22.4074 cm", txt)

    def test_manifest_guard_rejects_production_setup(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "manifest.json").write_text(json.dumps(
                {"material": "aluminium", "composition": "perelement",
                 "wall_geometry": "shell", "grid_gcm2": [20.0]}))
            with self.assertRaises(SystemExit):
                A._check_manifest(p, "perelement")

    def test_spot_covers_shell(self):
        self.assertAlmostEqual(A.shell_r_out_cm(50.0), 33.5185, places=3)
        self.assertLess(A.shell_r_out_cm(A.DEPTH), A.SPOT_CM)


class Insert(unittest.TestCase):
    def test_new_point_added_others_untouched(self):
        K = A.insert_anchor(SHIPPED, _fake_built(20.0))
        self.assertEqual(len(K["points"]), len(SHIPPED["points"]) + 1)
        for old, new in zip(SHIPPED["points"], K["points"]):
            self.assertEqual(old, new)
        p = K["points"][-1]
        self.assertEqual(p["wall_gcm2"], 20.0)
        self.assertEqual(p["seeds"], 16)
        p50 = next(q for q in SHIPPED["points"] if q["wall_gcm2"] == 50.0)
        for name, sp in p["species"].items():
            for key in ("z", "a", "abundance", "particle", "group", "nodes_pernuc_mev"):
                self.assertEqual(sp[key], p50["species"][name][key])
        self.assertIn("anchor20_spot45", K["meta"])
        self.assertEqual(sorted(K["meta"]["areal_grid_gcm2"]), [0.0, 2.025, 10.0, 20.0, 50.0])
        self.assertEqual(SHIPPED["meta"].get("anchor20_spot45"), None)  # no aliasing

    def test_duplicate_and_node_mismatch_rejected(self):
        K = A.insert_anchor(SHIPPED, _fake_built(20.0))
        with self.assertRaises(SystemExit):
            A.insert_anchor(K, _fake_built(20.0))
        bad = _fake_built(20.0)
        bad["tail"]["species"]["H"]["nodes_pernuc_mev"] = [1.0, 2.0]
        with self.assertRaises(SystemExit):
            A.insert_anchor(SHIPPED, bad)


class FoldClosure(unittest.TestCase):
    def test_candidate_folds_at_new_anchor(self):
        K = A.insert_anchor(SHIPPED, _fake_built(20.0))
        with tempfile.TemporaryDirectory() as d:
            cand = Path(d) / "cand.json"
            cand.write_text(json.dumps(K))
            live = A.fold_table(None, (19.0,))
            ship = A.fold_table(PRE20, (10.0, 19.0, 20.0, 50.0))
            new = A.fold_table(cand, (10.0, 19.0, 20.0, 50.0))
        for ad in (10.0, 50.0):          # bracketing anchors unchanged
            self.assertAlmostEqual(new[ad]["E"] / ship[ad]["E"], 1.0, places=9)
        self.assertEqual(new[20.0]["t"], 1.0)                 # lands on the anchor (hi end)
        self.assertAlmostEqual(new[20.0]["E_ps"] / new[20.0]["E"], 1.0, places=9)
        self.assertTrue(0.0 < new[19.0]["t"] < 1.0)
        # the patch is scoped: the shipped fold is restored afterwards
        again = A.fold_table(None, (19.0,))
        self.assertAlmostEqual(again[19.0]["E"], live[19.0]["E"], places=9)

    def test_promoted_kernel_carries_the_anchor(self):
        live = json.loads(A.SHIPPED.read_text())
        self.assertIn(20.0, [p["wall_gcm2"] for p in live["points"]])
        self.assertIn("anchor20_spot45", live["meta"])
        # 176.5 at the 20 anchor's promotion; 207.9 since the 2026-12-14 floor lift
        self.assertAlmostEqual(A.fold_table(None, (19.0,))[19.0]["E"], 207.9, delta=0.1)


if __name__ == "__main__":
    unittest.main()
