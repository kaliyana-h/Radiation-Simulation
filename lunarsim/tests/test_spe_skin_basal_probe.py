"""Basal-layer probe harness (paper/spe_skin_basal_probe.py). No TOPAS.

Checks: fine layers tile the skin shell, with basal = 50-100 um; .4f-exact radii; bin
edges are contiguous over 10-40 MeV and meet a production node; a bin run swaps every
ring's mono energy for a uniform Continuous spectrum (and nothing else); a flat
fake response gives node == bin fold, with every ratio = 1; the bin fold is the
exact K2021 integral for a flat response; the spectrum smoke check accepts
uniform energies and rejects discrete / out-of-range ones; the thresholds are ordered."""
import contextlib
import importlib.util
import io
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from lunarsim.kernel_gen import templates

_REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("spe_skin_basal_probe_t",
                                               _REPO / "paper" / "spe_skin_basal_probe.py")
bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bp)
sc, sdk = bp.sc, bp.sdk


class Layers(unittest.TestCase):
    def test_tiling_and_basal(self):
        sv = sc.subvolumes(bp.FINE_LAYERS)
        self.assertEqual(len(sv), len(bp.FINE_LAYERS) * len(sc.ZENITH_BANDS))
        d = {n: (a, b) for n, a, b in bp.FINE_LAYERS}
        self.assertAlmostEqual(d[bp.BASAL[0]][0], 0.005)
        self.assertAlmostEqual(d[bp.BASAL[-1]][1], 0.010)
        r_in, r_out = sc.skin_shell()
        tot = sum(sc.mass(a, b, t0, t1) for _n, a, b, t0, t1 in sv)
        self.assertAlmostEqual(tot, 4 * math.pi / 3 * (r_out ** 3 - r_in ** 3), places=6)
        for _n, a, b, *_ in sv:          # radii survive the .4f geometry text
            self.assertAlmostEqual(float(f"{a:.4f}"), a, places=12)
            self.assertAlmostEqual(float(f"{b:.4f}"), b, places=12)

    def test_skin_cap_default_unchanged(self):
        self.assertEqual(len(sc.subvolumes()), len(sc.LAYERS) * len(sc.ZENITH_BANDS))
        self.assertEqual(sc.build_param_file("aluminium", 5.0, 100.0, 1),
                         sc.build_param_file("aluminium", 5.0, 100.0, 1, layers=sc.LAYERS))


class Bins(unittest.TestCase):
    def test_edges(self):
        e = bp.bin_edges()
        self.assertEqual(len(e), bp.N_BINS + 1)
        self.assertAlmostEqual(e[0], bp.BIN_LO)
        self.assertEqual(e[-1], bp.BIN_HI)
        self.assertTrue(all(b > a for a, b in zip(e, e[1:])))
        self.assertIn(bp.BIN_HI, sdk.NODES_MEV)
        self.assertEqual(bp.hi_nodes()[0], bp.BIN_HI)

    def test_spectrum_lines(self):
        L = bp.spectrum_lines("K3", 10.0, 12.0)
        self.assertIn('"Continuous"', L[0])
        self.assertTrue(L[1].startswith("dv:So/K3/BeamEnergySpectrumValues  = 6 9.999 10 10.5"))
        self.assertTrue(L[1].endswith("12 MeV"))
        self.assertEqual(L[2], "uv:So/K3/BeamEnergySpectrumWeights = 6 0 1 1 1 1 1")

    def test_ramp_model_of_pc_smoke(self):
        # the failed PC smoke: TOPAS ramp from 0 under the old 5-point lines
        rng = random.Random(7)
        v = [10 * math.sqrt(rng.random()) if rng.random() < 1 / 7 else rng.uniform(10, 40)
             for _ in range(20000)]
        r = bp.spectrum_check(v)
        self.assertFalse(r["pass"])
        self.assertAlmostEqual(r["n_below"] / 20000, 1 / 7, delta=0.01)
        self.assertAlmostEqual(r["mean_below"], 20 / 3, delta=0.2)

    def test_bin_param_file(self):
        n_ring = len(templates._ring_directions())
        mono = bp.build_param_file("evasuit", 0.25, "node", 2, 1)
        b = bp.build_param_file("evasuit", 0.25, "bin", 3, 1)
        self.assertEqual(mono, sc.build_param_file("evasuit", 0.25, sdk.NODES_MEV[2], 1,
                                                   layers=bp.FINE_LAYERS))
        self.assertNotIn("/BeamEnergy ", b)
        self.assertNotIn("BeamEnergySpread", b)
        self.assertEqual(b.count('BeamEnergySpectrumType    = "Continuous"'), n_ring)
        self.assertEqual(b.count("BeamEnergySpectrumWeights"), n_ring)
        self.assertIn("uniform", b)
        # everything except the beam-energy lines and header is identical
        strip = lambda t: [ln for ln in t.splitlines()
                           if "BeamEnergy" not in ln and "proton E" not in ln]
        self.assertEqual(strip(mono), strip(b))
        self.assertIn("Shell_skin_bas1_z0", b)


def _fake(out, man, fn):
    vols = bp.skin_volumes()
    for r in man["runs"]:
        edges = bp.manifest_edges(man, r["material"], r["wall_gcm2"])
        phi = sc._phi(r["material"], r["wall_gcm2"])
        d = out / "runs" / r["name"]
        for v in vols:
            for q in sdk.QUANTS:
                if r["kind"] == "node":
                    val = fn(v, man["nodes_mev"][r["idx"]])
                else:
                    val = fn(v, math.sqrt(edges[r["idx"]] * edges[r["idx"] + 1]))
                (d / f"{sdk.csv_name(v, q)}.csv").write_text(f"# x\n{val * phi!r}\n")


class RoundTrip(unittest.TestCase):
    def _run(self, fn, seeds=2):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            pts = [("evasuit", 0.25)]
            bp.emit(td / "b", points=pts, seeds=seeds)
            man = json.loads((td / "b" / "manifest.json").read_text())
            self.assertEqual(len(man["runs"]), (len(sdk.NODES_MEV) + bp.N_BINS) * seeds)
            _fake(td / "b", man, fn)
            K = bp.collect(td / "b", td / "k.json")
            return K, bp.analyse(K, events=("aug1972",))["aug1972"][0]

    def test_flat_response(self):
        K, r = self._run(lambda v, e: 1e-9)
        for meth in ("node", "bin"):
            for k in ("cap", "basal_cap", "bas0", "der2"):
                self.assertAlmostEqual(r[meth][k], 1.0, places=9)
        self.assertAlmostEqual(r["bin"]["avg"] / r["node"]["avg"], 1.0, places=6)
        self.assertAlmostEqual(r["basal_bin_over_node"], 1.0, places=9)
        # flat response -> total fluence above 10 MeV (both folds)
        tot = sum(sdk._k2021_bins("aug1972", [10.0, sdk.NODES_MEV[-1]]))
        self.assertAlmostEqual(r["bin"]["avg"] / (1e-9 * tot), 1.0, places=6)

    def test_spike_between_nodes(self):
        # a basal spike at 12-13 MeV that no node samples: node fold misses it,
        # bin fold catches it -> basal bin/node > 1, deep dermis unaffected
        def fn(v, e):
            if "_bas" in v and v.endswith("_z0") and 11.5 < e < 13.5:
                return 1e-6
            return 1e-9
        _K, r = self._run(fn)
        self.assertGreater(r["basal_bin_over_node"], 2.0)
        self.assertAlmostEqual(r["bin"]["der2"] / r["node"]["der2"],
                               r["node"]["avg"] / r["bin"]["avg"], places=6)

    def test_missing_output_fails(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            bp.emit(td / "b", points=[("aluminium", 0.5)], seeds=1)
            with self.assertRaises(SystemExit):
                bp.collect(td / "b", td / "k.json")


class AlSet(unittest.TestCase):
    WINDOWS = {0.0: (10, 40), 2.0: (20, 85), 5.0: (30, 140), 10.0: (50, 240),
               20.0: (70, 350)}

    def test_windows_span_threshold_and_are_nodes(self):
        for m, w in bp.AL_POINTS:
            lo, hi = bp.bin_window(m, w, "al")
            self.assertEqual((lo, hi), self.WINDOWS[w])
            self.assertIn(lo, sdk.NODES_MEV)
            self.assertIn(hi, sdk.NODES_MEV)
            if w > 0:
                self.assertLess(lo, bp.basal_threshold_mev(m, w, 0.005))
                self.assertGreater(hi, bp.basal_threshold_mev(m, w, 0.010))
            e = bp.point_edges(m, w, "al")
            self.assertEqual((e[0], e[-1]), (lo, hi))
            for a, b in zip(e, e[1:]):              # same log width as the thin set
                self.assertAlmostEqual(math.log(b / a), math.log(bp.BIN_RATIO), delta=0.002)
        self.assertEqual(bp.point_edges("evasuit", 0.25), bp.bin_edges())

    def test_bin_param_file_window(self):
        e = bp.point_edges("aluminium", 5.0, "al")
        b = bp.build_param_file("aluminium", 5.0, "bin", 0, 1, edges=e)
        self.assertIn("BeamEnergySpectrumValues  = 6 29.999 30 ", b)

    def _run(self, fn, pts, seeds=2):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            n = bp.emit(td / "b", points=pts, seeds=seeds, probe_set="al")
            man = json.loads((td / "b" / "manifest.json").read_text())
            self.assertEqual(man["probe_set"], "al")
            self.assertNotIn("bin_edges_mev", man)
            _fake(td / "b", man, fn)
            K = bp.collect(td / "b", td / "k.json")
            return n, K, bp.analyse(K, events=("aug1972",))["aug1972"]

    def test_flat_response_full_integral(self):
        # node below 30 + bins 30-140 + node above: flat response -> total fluence
        n, K, rows = self._run(lambda v, e: 1e-9, [("aluminium", 5.0)])
        self.assertEqual(n, (len(sdk.NODES_MEV) + 40) * 2)
        r = rows[0]
        self.assertEqual(r["window_mev"], (30.0, 140.0))
        for k in ("cap", "basal_cap", "der2"):
            self.assertAlmostEqual(r["bin"][k], 1.0, places=9)
        tot = sum(sdk._k2021_bins("aug1972", [10.0, sdk.NODES_MEV[-1]]))
        self.assertAlmostEqual(r["bin"]["avg"] / (1e-9 * tot), 1.0, places=6)
        self.assertAlmostEqual(r["bin"]["avg"] / r["node"]["avg"], 1.0, places=6)

    def test_lower_part_is_node_fold(self):
        # response only below the window: bin fold == node fold exactly
        fn = lambda v, e: 1e-9 * (1.0 if e < 25 else 0.0) + 1e-15
        _n, _K, rows = self._run(fn, [("aluminium", 5.0)])
        r = rows[0]
        self.assertAlmostEqual(r["bin"]["avg"] / r["node"]["avg"], 1.0, delta=1e-3)

    def test_count(self):
        n = sum(len(sdk.NODES_MEV) + len(bp.point_edges(m, w, "al")) - 1
                for m, w in bp.AL_POINTS) * sdk.SEEDS
        self.assertEqual(n, 2816)

    def test_thin_json_without_point_edges(self):
        # a 7240229-era JSON has bin edges in meta only
        _n, K, _ = self._run(lambda v, e: 1e-9, [("aluminium", 0.0)])
        for p in K["points"]:
            p.pop("bin_edges_mev")
        K["meta"]["bin_edges_mev"] = bp.bin_edges()
        r = bp.analyse(K, events=("aug1972",))["aug1972"][0]
        self.assertEqual(r["window_mev"], (10.0, 40.0))


class PolySet(unittest.TestCase):
    WINDOWS = {0.5: (10, 50), 1.0: (15, 70), 2.0: (20, 100), 5.0: (40, 170),
               10.0: (50, 290), 20.0: (85, 420)}

    def test_windows_span_threshold(self):
        self.assertEqual([w for _m, w in bp.POLY_POINTS], sorted(self.WINDOWS))
        for m, w in bp.POLY_POINTS:
            self.assertEqual(m, "polyethylene")
            lo, hi = bp.bin_window(m, w, "poly")
            self.assertEqual((lo, hi), self.WINDOWS[w])
            self.assertLess(lo, bp.basal_threshold_mev(m, w, 0.005))
            self.assertGreater(hi, bp.basal_threshold_mev(m, w, 0.010))
            # CH2 stops more per g/cm2 than Al: threshold above the same-g/cm2 Al one
            self.assertGreater(bp.basal_threshold_mev(m, w, 0.005),
                               bp.basal_threshold_mev("aluminium", w, 0.005))

    def test_param_file_is_poly(self):
        e = bp.point_edges("polyethylene", 5.0, "poly")
        b = bp.build_param_file("polyethylene", 5.0, "bin", 0, 1, edges=e)
        self.assertIn("BeamEnergySpectrumValues  = 6 39.999 40 ", b)
        self.assertIn("G4_POLYETHYLENE", b)
        self.assertNotIn("G4_Al", b)

    def test_count(self):
        n = sum(len(sdk.NODES_MEV) + len(bp.point_edges(m, w, "poly")) - 1
                for m, w in bp.POLY_POINTS) * sdk.SEEDS
        self.assertEqual(n, 3480)

    def test_emit_collect_flat(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            td = Path(td)
            bp.emit(td / "b", points=[("polyethylene", 2.0)], seeds=2, probe_set="poly")
            man = json.loads((td / "b" / "manifest.json").read_text())
            self.assertEqual(man["probe_set"], "poly")
            _fake(td / "b", man, lambda v, e: 1e-9)
            K = bp.collect(td / "b", td / "k.json")
            r = bp.analyse(K, events=("aug1972",))["aug1972"][0]
        self.assertEqual(r["window_mev"], (20.0, 100.0))
        self.assertAlmostEqual(r["bin"]["avg"] / r["node"]["avg"], 1.0, places=6)


class SpectrumSmoke(unittest.TestCase):
    def test_param_file(self):
        t = bp.smoke_param_file()
        self.assertIn('s:Sc/PS/Quantity = "PhaseSpace"', t)
        self.assertIn('"Probe/AnySurface"', t)
        self.assertIn('"Continuous"', t)
        self.assertNotIn("/BeamEnergy ", t)

    def test_uniform_passes(self):
        rng = random.Random(3)
        r = bp.spectrum_check([rng.uniform(10, 40) for _ in range(20000)])
        self.assertTrue(r["pass"], r)

    def test_discrete_fails(self):
        vals = [10 + 7.5 * (k % 5) for k in range(20000)]
        self.assertFalse(bp.spectrum_check(vals)["pass"])

    def test_triangular_fails(self):
        rng = random.Random(4)
        self.assertFalse(bp.spectrum_check(
            [rng.triangular(10, 40, 10) for _ in range(20000)])["pass"])

    def test_out_of_range_fails(self):
        rng = random.Random(5)
        v = [rng.uniform(10, 40) for _ in range(20000)] + [45.0]
        self.assertFalse(bp.spectrum_check(v)["pass"])

    def test_read_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "ps_smoke.phsp").write_text(
                "0 0 5 0 0 12.5 1 2212 1 1\n1 0 5 0 0 33.25 1 2212 1 1\nbad\n")
            self.assertEqual(bp.read_smoke(Path(td)), [12.5, 33.25])


class Threshold(unittest.TestCase):
    def test_ordering(self):
        t50 = bp.basal_threshold_mev("evasuit", 0.25, 0.005)
        t100 = bp.basal_threshold_mev("evasuit", 0.25, 0.010)
        al = bp.basal_threshold_mev("aluminium", 1.0, 0.005)
        self.assertLess(t50, t100)
        self.assertGreater(t50, 10.0)       # suit basal threshold sits above the floor
        self.assertLess(t50, 25.0)
        self.assertGreater(al, t50)


if __name__ == "__main__":
    unittest.main()
