"""paper/qbar_breakdown: decomposition identity, band map, kernel closure, flood bands."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from paper import qbar_breakdown as Q  # noqa: E402


def _bands(**kw):
    out = {b: {"D": 0.0, "H": 0.0} for b in Q.BANDS}
    for b, (d, q) in kw.items():
        out[b] = {"D": d, "H": d * q}
    return out


class Arithmetic(unittest.TestCase):
    def test_decompose_is_exact(self):
        k = _bands(H=(0.72, 1.65), He=(0.2, 1.8), C=(0.05, 2.5), Si=(0.02, 3.3),
                   Fe=(0.01, 6.1))
        f = {b: {"D": v["D"] * s, "H": v["H"] * s * r} for (b, v), s, r in
             zip(k.items(), (0.95, 1.0, 1.3, 1.6, 2.0), (1.1, 1.05, 1.2, 1.4, 1.5))}
        d = Q.decompose(k, f)
        self.assertAlmostEqual(d["gap"], d["mix"] + d["qterm"], places=12)
        self.assertAlmostEqual(d["Q_k"], Q.qbar(k))
        self.assertAlmostEqual(sum(r["mix"] for r in d["bands"].values()), d["mix"])

    def test_identical_fields_zero_gap(self):
        k = _bands(H=(1.0, 1.6), Fe=(0.1, 6.0))
        d = Q.decompose(k, json.loads(json.dumps(k)))
        self.assertAlmostEqual(d["gap"], 0.0)
        self.assertAlmostEqual(d["D_ratio"], 1.0)

    def test_band_map_covers_kernel_and_flood_species(self):
        from lunarsim import jobs, dosimetry as D
        with D.use_model(D.current_model().flood()):
            flood = [r[0] for r in jobs.active_composition(400.0)]
        self.assertEqual(sorted(flood), sorted(Q.BANDS))
        for n in flood:
            self.assertEqual(Q.BAND_OF[n], n)
        K = json.loads((_REPO / "lunarsim/data/gcr_thinwall_kernel_perelem.json").read_text())
        for p in K["points"]:
            self.assertTrue(set(p["species"]) <= set(Q.BAND_OF))

    def test_volume_weights(self):
        w = Q.shell_volume_weights([["core", 0, 4], ["skin", 4, 5]])
        self.assertAlmostEqual(w["core"], 64 / 125)
        self.assertAlmostEqual(sum(w.values()), 1.0)


class KernelSide(unittest.TestCase):
    def test_anchor_closure_and_headline(self):
        from lunarsim import dosimetry as D
        kb = Q.kernel_breakdown(50.0)
        self.assertEqual(kb["t"], 0.0)
        for c in kb["closure_D"].values():
            self.assertAlmostEqual(c, 1.0, places=9)
        a = D.assess_gcr_thinwall(Q.al_dome(50.0), phi_MV=400.0)
        self.assertAlmostEqual(Q.qbar(kb["bands"]["eff"]), a.quality_factor, places=9)
        sh = kb["shells"]["skin"]
        self.assertAlmostEqual(Q.qbar(kb["bands"]["skin"]), sh["H"] / sh["D"], places=9)

    def test_between_anchors_flagged(self):
        kb = Q.kernel_breakdown(19.0)
        self.assertTrue(0.0 < kb["t"] < 1.0)
        fl = {"skin": {"Q": 2.3}, "phantom": {"Q": 2.2},
              "bands": {"skin": kb["bands"]["skin"], "phantom": kb["bands"]["sphere"]}}
        buf = io.StringIO()
        with redirect_stdout(buf):
            Q.print_compare(kb, fl)
        self.assertIn("interpolation ambiguity", buf.getvalue())


class FloodSide(unittest.TestCase):
    def _assess(self, scale):
        contrib = [{"species": n, "dose_rate_gy_s": d * scale, "doseeq_rate_sv_s": d * scale * q}
                   for n, d, q in (("H", 1.0, 1.7), ("He", 0.3, 1.9), ("C", 0.08, 2.9),
                                   ("Si", 0.04, 4.0), ("Fe", 0.02, 7.0))]
        D = sum(c["dose_rate_gy_s"] for c in contrib)
        H = sum(c["doseeq_rate_sv_s"] for c in contrib)
        return SimpleNamespace(contributions=contrib, quality_factor=H / D, dose_rate_gy_s=D,
                               rel_err=0.02, eq_rel_err=0.03, neutron_fraction=0.1,
                               neutral_dose_fraction=0.05)

    def test_flood_bands_and_compare_roundtrip(self):
        res = SimpleNamespace(skin_dose_rel_err=0.02, skin_doseeq_rel_err=0.04,
                              dose_rel_err=0.03, phantom_doseeq_rel_err=0.05,
                              neutron_doseeq_fraction=0.2, neutral_dose_fraction=0.1,
                              n_batches=6)
        fl = Q.flood_bands(self._assess(1.0), self._assess(0.9),
                           [(("Fe", "x", 26, 56, 1, "g"), res)])
        self.assertAlmostEqual(Q.qbar(fl["bands"]["skin"]), fl["skin"]["Q"])
        self.assertEqual(Q._q_sigma(fl, "skin", Q.BANDS)["Fe"], 0.04)
        kb = Q.kernel_breakdown(50.0)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "al50.json").write_text(json.dumps({"kernel": kb, "flood": fl}))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = Q.main(["compare", d])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            for tag in ("[skin]", "[sphere]", "[eff]", "per-species-Q"):
                self.assertIn(tag, out)


if __name__ == "__main__":
    unittest.main()
