"""Regression tests for the 2026-12-27 review of the dosimetry and the GUI."""
import base64
import importlib.util
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from dash import no_update

from lunarsim import dosimetry as d
from lunarsim import gui, headline_context as hc, jobs, trajviz
from lunarsim.bridge import RunResult
from lunarsim.spec import HabitatSpec, WallLayer

REPO = Path(__file__).resolve().parents[2]
RHO = {"aluminium": 2.7, "water": 1.0, "polyethylene": 0.94}


def _wall(mat, gcm2):
    return HabitatSpec(name="t", shape="dome", inner_radius_cm=400.0,
                       walls=[WallLayer(mat, gcm2 / RHO[mat])])


def _assess(spec, event):
    try:
        res = RunResult(spec=spec)
    except TypeError:
        res = type("R", (), {"spec": spec})()
    return d.assess_spe(res, gui._spe_scenario(event))


def _load(path):
    s = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[s.name] = m          # dataclasses looks the module up by name
    s.loader.exec_module(m)
    return m


class SpeErrors(unittest.TestCase):
    def test_aug1972_water_error_not_understated(self):
        a = _assess(_wall("water", 75.0), "aug1972")
        self.assertEqual(a.kernel_material, "water")
        self.assertGreater(a.bfo_rel_err, 0.15)      # was 9%, now ~22%
        self.assertLess(a.bfo_rel_err, 0.30)

    def test_effective_error_adds_correlated_shells_linearly(self):
        spec = _wall("aluminium", 20.0)
        sc = gui._spe_scenario("feb1956")
        a = _assess(spec, "feb1956")
        sh = d.fold_spe(sc, spec)["shells"]
        rels = [v["N"][1] / v["N"][0] for v in sh.values() if v["N"][0] > 0]
        # a weighted linear sum lies between the smallest and largest shell error;
        # a quadrature sum of five shells would fall below that range or near it
        self.assertGreaterEqual(a.effective_rel_err, min(rels) * 0.999)
        self.assertLessEqual(a.effective_rel_err, max(rels) * 1.001)

    def test_in_grid_tolerates_rounding(self):
        self.assertTrue(d._in_grid(200.00000000000003, 0.0, 200.0))
        self.assertFalse(d._in_grid(200.1, 0.0, 200.0))

    def test_phi_error_uses_orbit_kernel(self):
        spec = _wall("aluminium", 10.0)
        seen = []
        real = d.fold_gcr_thinwall

        def spy(*a, **k):
            seen.append(k.get("vacuum"))
            return real(*a, **k)
        with mock.patch.object(d, "fold_gcr_thinwall", spy):
            self.assertGreater(d.phi_rel_err_kernel(spec, 400.0, orbit=True), 0)
        self.assertEqual(seen, [True] * 3)


class BorrowedSkinFactor(unittest.TestCase):
    def test_water_borrows_and_says_so(self):
        w = d.skin_max_factor(10.0, "oct1989", material="water")
        donor = w["borrowed"]
        self.assertTrue(donor)
        self.assertEqual(w["factor"],
                         d.skin_max_factor(10.0, "oct1989", material=donor)["factor"])
        self.assertFalse(d.skin_max_factor(10.0, "oct1989").get("borrowed"))
        text, _ = hc.spe_skin_note(_assess(_wall("water", 10.0), "oct1989"))
        self.assertIn("applied provisionally to water", text)

    def test_near_limit_lower_bound_is_shown(self):
        def card(frac, lower):
            a = mock.Mock(skin_mgy_eq=100.0, skin_max_mgy_eq=100.0,
                          skin_max_lower_bound=lower)
            a.skin_fraction_of_limit.return_value = frac
            return str(gui._spe_skin_card_lines(a))
        self.assertEqual(card(0.9, False), "[]")
        self.assertEqual(card(0.7, True), "[]")
        self.assertIn("lower bound", card(0.9, True))
        self.assertNotEqual(card(1.2, False), "[]")


class SpeOnlyJobs(unittest.TestCase):
    def _job(self, **kw):
        return jobs.Job(id="x", spec=_wall("aluminium", 54.0), tier=jobs.QUICK_LOOK,
                        target_rel_err=0.1, max_batches=8, **kw)

    def test_no_transport_at_any_thickness(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("LUNARSIM_THINWALL_MC", None)
            self.assertTrue(jobs.kernel_only_applies(
                self._job(spe=gui._spe_scenario("feb1956"))))
            self.assertFalse(jobs.kernel_only_applies(self._job()))

    def test_opt_out(self):
        with mock.patch.dict(os.environ, {"LUNARSIM_THINWALL_MC": "1"}):
            self.assertFalse(jobs.kernel_only_applies(
                self._job(spe=gui._spe_scenario("feb1956"))))


class GuiInputs(unittest.TestCase):
    IDS = [{"index": 0}, {"index": 1}]

    def test_signature_follows_every_setting(self):
        spec = _wall("aluminium", 20.0)
        base = gui._spec_sig(spec, phi=400)
        self.assertNotEqual(base, gui._spec_sig(spec, phi=1100))
        self.assertNotEqual(base, gui._spec_sig(spec, phi=400, orbit_block=0.0015))
        self.assertNotEqual(base, gui._spec_sig(spec, phi=400, horizon_deg=20.0))
        # no ground in orbit: the horizon must not mark a result stale
        self.assertEqual(gui._spec_sig(spec, phi=400, orbit_block=0.0015),
                         gui._spec_sig(spec, phi=400, orbit_block=0.0015, horizon_deg=20.0))

    def test_layer_problems(self):
        L = lambda *t: gui._layers_from_components(["aluminium"] * len(t),
                                                   self.IDS[:len(t)], list(t))
        self.assertIsNone(gui._layer_problem(L("200")))
        self.assertIn("not a number", gui._layer_problem(L("20x")))
        self.assertIn("negative", gui._layer_problem(L("-5")))
        self.assertIn("5,000", gui._layer_problem(L("6000")))
        self.assertIn("at least one", gui._layer_problem(L("", "")))
        self.assertIsNone(gui._layer_problem(L(""), "eva"))

    def test_no_dose_clears_the_old_numbers(self):
        out = gui._no_dose("b", "s", "why")
        self.assertEqual(out[2], gui.PLACEHOLDER_METRICS)
        self.assertIn("why", str(out[3]))
        self.assertEqual(out[5:], (None, None))

    def _save(self, **kw):
        a = dict(n=1, shape="dome", inner_r=4.0, mats=["aluminium", "water"],
                 ids=self.IDS, thks=["50", "100"], active=[0, 1], length=8.0,
                 burial=0.5, site="mare", phi=gui.PHI_PRESETS[-1][0], orbit="surface",
                 horizon=gui.HORIZON_PRESETS[-1][0],
                 spe="aug1972", sky=None, scenario=None)
        a.update(kw)
        return gui._save_design(**a)

    @staticmethod
    def _reload(content):
        return gui._load_design("data:application/json;base64,"
                                + base64.b64encode(content.encode()).decode())

    def test_save_load_round_trip(self):
        out = self._reload(self._save()["content"])
        self.assertEqual(len(out), 15)
        self.assertEqual(out[0], "dome")
        self.assertAlmostEqual(float(out[1]), 4.0)
        self.assertEqual([float(t) for t in out[7][:2]], [50.0, 100.0])
        self.assertEqual(tuple(out[9:13]),
                         (gui.PHI_PRESETS[-1][0], "surface",
                          gui.HORIZON_PRESETS[-1][0], "aug1972"))

    def test_bad_layer_is_not_saved(self):
        self.assertIs(self._save(thks=["50", "abc"]), no_update)

    def test_clamped_values_are_reported(self):
        data = json.loads(self._save()["content"])
        data["inner_radius_cm"] = 2000.0
        out = self._reload(json.dumps(data))
        self.assertAlmostEqual(float(out[1]), gui.INNER_R_MAX_M)
        self.assertIn("radius", str(out[8]))


class Cascade(unittest.TestCase):
    def test_timeout_is_a_clear_error(self):
        with mock.patch.object(trajviz, "build_cascade_run",
                               return_value=Path("c.txt")), \
             mock.patch.object(trajviz.subprocess, "run",
                               side_effect=subprocess.TimeoutExpired("topas", 900)):
            with self.assertRaisesRegex(RuntimeError, "15 minutes"):
                trajviz.run_cascade(_wall("aluminium", 5.0), run_dir="/nonexistent")

    def test_solar_phase_reaches_the_run(self):
        with mock.patch.object(gui, "ctx", mock.Mock(triggered_id="cascade-btn")), \
             mock.patch.object(gui, "run_cascade",
                               side_effect=RuntimeError("stop")) as rc:
            out = gui._cascade(1, "family", "dome", 4.0, ["aluminium"], [{"index": 0}],
                               ["50"], [0], 8.0, 0.5, "mare", None, phi=1100)
        self.assertEqual(rc.call_args.kwargs["phi_mv"], 1100.0)
        self.assertIn("stop", str(out[2]))


class WaterSeedsTooling(unittest.TestCase):
    def test_seeds_option(self):
        m = _load(REPO / "paper" / "kernel_material_perelem.py")
        with self.assertRaises(SystemExit):
            m.anchors_for("water", None, None, 16)
        txt = repr(m.anchors_for("water", None, [10.0, 20.0], 16))
        self.assertNotIn("'seeds_base': 4", txt)
        self.assertEqual(txt.count("16"), 4)          # base and tail, two anchors


if __name__ == "__main__":
    unittest.main()
