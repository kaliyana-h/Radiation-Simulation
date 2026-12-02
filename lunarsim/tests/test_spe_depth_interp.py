"""SPE depth interpolation (fold, then PCHIP ln D vs ln z) on the shipped Al kernel.

Target-blind: checks only against the kernel's own MC depths. A leave-one-out pass
drops each interior depth, predicts it from the others, and requires the prediction
to be close. It must also beat the old method, which blended R per node and then
folded it."""
import math
import unittest

from lunarsim import dosimetry


def _fold_fn(weights):
    def fold(point):
        return {o: {q: dosimetry._spe_fold_loglog(point["R"][o][q], point["Rsem"][o][q],
                                                  weights)[0]
                    for q in ("D", "N")}
                for o in point["R"]}
    return fold


def _drop(K, k):
    pts = sorted(K["H"]["points"], key=lambda p: p["wall_gcm2"])
    return {**K, "H": {**K["H"], "points": pts[:k] + pts[k + 1:]}}


class SpeDepthInterp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.K = dosimetry._load_spe_depth_kernel("aluminium")
        nodes = tuple(cls.K["meta"]["nodes_mev"])
        cls.folds = {ev: _fold_fn(dosimetry._spe_loglog_weights(ev, None, None, nodes,
                                                                  model="k2021"))
                     for ev in ("feb1956", "aug1972")}
        cls.pts = sorted(cls.K["H"]["points"], key=lambda p: p["wall_gcm2"])
        cls.ws = [p["wall_gcm2"] for p in cls.pts]

    def test_exact_on_grid(self):
        fold = self.folds["feb1956"]
        for p in self.pts:
            got = dosimetry._spe_depth_interp(self.K, p["wall_gcm2"], fold)
            self.assertEqual(got, fold({"R": p["R"], "Rsem": p["Rsem"]}))

    def test_outside_grid_raises(self):
        with self.assertRaises(ValueError):
            dosimetry._spe_depth_interp(self.K, self.ws[-1] * 1.01, self.folds["feb1956"])

    def test_first_interval_from_zero(self):
        self.assertEqual(self.ws[0], 0.0)
        fold = self.folds["aug1972"]
        z = 0.5 * self.ws[1]
        got = dosimetry._spe_depth_interp(self.K, z, fold)
        a = fold({"R": self.pts[0]["R"], "Rsem": self.pts[0]["Rsem"]})
        b = fold({"R": self.pts[1]["R"], "Rsem": self.pts[1]["Rsem"]})
        for o in got:
            for q in got[o]:
                lo, hi = sorted((a[o][q], b[o][q]))
                self.assertTrue(lo <= got[o][q] <= hi, (o, q, got[o][q], lo, hi))

    def test_leave_one_out_beats_per_node_blend(self):
        new, old = [], []
        for ev, fold in self.folds.items():
            for k in range(2, len(self.pts) - 1):  # interior, keep the 0 point
                p = self.pts[k]
                z = p["wall_gcm2"]
                Kd = _drop(self.K, k)
                meas = fold({"R": p["R"], "Rsem": p["Rsem"]})
                pn = dosimetry._spe_depth_interp(Kd, z, fold)
                po = fold(dosimetry._spe_depth_point(Kd, z))
                for o in meas:
                    for q in meas[o]:
                        new.append(pn[o][q] / meas[o][q])
                        old.append(po[o][q] / meas[o][q])
        lnew = [math.log(r) for r in new]
        lold = [math.log(r) for r in old]
        mean_new = math.exp(sum(lnew) / len(lnew))
        rms_new = math.sqrt(sum(x * x for x in lnew) / len(lnew))
        rms_old = math.sqrt(sum(x * x for x in lold) / len(lold))
        self.assertAlmostEqual(mean_new, 1.0, delta=0.06)
        self.assertLess(max(abs(x) for x in lnew), math.log(1.30))
        self.assertLess(rms_new, rms_old)


if __name__ == "__main__":
    unittest.main()
