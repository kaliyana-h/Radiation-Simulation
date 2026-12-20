"""Per-element material kernels (polyethylene / EVA laminate): dosimetry dispatch with
aluminium fallback, and the build harness paper/kernel_material_perelem.py."""
import copy
import dataclasses
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lunarsim import dosimetry  # noqa: E402
from lunarsim.spec import HabitatSpec, WallLayer  # noqa: E402


def _harness():
    spec = importlib.util.spec_from_file_location(
        "kernel_material_perelem", REPO / "paper" / "kernel_material_perelem.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


def _poly_spec():
    return HabitatSpec(name="poly", shape="dome", inner_radius_cm=750.0,
                       walls=[WallLayer("polyethylene", 5.0 / 0.94)])


def _pe_model():
    return dataclasses.replace(dosimetry.current_model(), perelement="perelement")


class _TempKernel:
    """Install a fake poly per-element kernel (Al kernel, R scaled) for one test."""

    def __init__(self, scale=0.5):
        self.scale = scale

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        K = copy.deepcopy(dosimetry._load_gcr_thinwall_kernel_perelem())
        K["meta"]["cal_material"] = "polyethylene"
        for p in K["points"]:
            for sp in p["species"].values():
                for o in sp["R"]:
                    for q in sp["R"][o]:
                        sp["R"][o][q] = [x * self.scale for x in sp["R"][o][q]]
        path = Path(self.tmp.name) / "poly.json"
        path.write_text(json.dumps(K))
        table = dict(dosimetry._GCR_THINWALL_KERNEL_PERELEM_MATERIAL, polyethylene=path)
        self.patch = mock.patch.object(dosimetry, "_GCR_THINWALL_KERNEL_PERELEM_MATERIAL",
                                       table)
        self.patch.start()
        dosimetry._load_gcr_thinwall_kernel_perelem_material.cache_clear()
        self.path = path
        return self

    def __exit__(self, *exc):
        self.patch.stop()
        dosimetry._load_gcr_thinwall_kernel_perelem_material.cache_clear()
        self.tmp.cleanup()


class MaterialDispatch(unittest.TestCase):
    def setUp(self):
        if not dosimetry._has_perelem_kernel():
            self.skipTest("aluminium per-element kernel not present")

    def test_falls_back_to_aluminium_when_material_file_absent(self):
        absent = {m: Path("/nonexistent") / f"{m}.json"
                  for m in dosimetry._GCR_THINWALL_KERNEL_PERELEM_MATERIAL}
        with mock.patch.object(dosimetry, "_GCR_THINWALL_KERNEL_PERELEM_MATERIAL", absent), \
                dosimetry.use_model(_pe_model()):
            spec = _poly_spec()
            self.assertEqual(dosimetry._gcr_fold_material(spec), "aluminium")
            r = dosimetry.fold_gcr_thinwall(spec, 400.0)
            self.assertEqual(r["kernel_path"], dosimetry._GCR_THINWALL_KERNEL_PERELEM)
            self.assertFalse(dosimetry._gcr_thinwall_calibrated(spec))

    def test_uses_material_kernel_when_present(self):
        spec = _poly_spec()
        with dosimetry.use_model(_pe_model()):
            al = dosimetry.fold_gcr_thinwall(spec, 400.0, material="aluminium")
            with _TempKernel(0.5) as tk:
                self.assertEqual(dosimetry._gcr_fold_material(spec), "polyethylene")
                r = dosimetry.fold_gcr_thinwall(spec, 400.0)
                self.assertEqual(r["kernel_path"], tk.path)
                self.assertAlmostEqual(r["E_sv_s"] / al["E_sv_s"], 0.5, places=9)
                self.assertTrue(dosimetry._gcr_thinwall_calibrated(spec))

    def test_aluminium_wall_unaffected_by_material_kernel(self):
        al_spec = HabitatSpec(name="al", shape="dome", inner_radius_cm=750.0,
                              walls=[WallLayer("aluminium", 5.0 / 2.7)])
        with dosimetry.use_model(_pe_model()):
            ref = dosimetry.fold_gcr_thinwall(al_spec, 400.0)
            with _TempKernel(0.5):
                r = dosimetry.fold_gcr_thinwall(al_spec, 400.0)
        self.assertEqual(r["kernel_path"], dosimetry._GCR_THINWALL_KERNEL_PERELEM)
        self.assertEqual(r["E_sv_s"], ref["E_sv_s"])


class Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = _harness()

    def test_every_anchor_inside_the_measured_null_fill(self):
        for m in self.h.ANCHORS:
            for a in self.h.anchors_for(m):
                self.assertLessEqual(self.h.fill(m, a), self.h.MAX_FILL, (m, a))

    def test_histories_keep_production_phantom_fluence(self):
        from lunarsim.kernel_gen import config, templates
        ref = templates.phi_ff(config.BEAM_SPOT_CM, config.HISTORIES)
        for m in self.h.ANCHORS:
            for a in self.h.anchors_for(m):
                self.assertLess(abs(a.phi_ff() / ref - 1.0), 0.06, (m, a))

    def test_plan_counts(self):
        p = self.h.plan("evasuit")
        self.assertEqual(p["runs"], 2 * (62 + 20) * 4)
        p = self.h.plan("polyethylene", seeds50=4)
        self.assertEqual(p["runs"], 3 * (62 + 20) * 4 + 4 * 20)

    def test_assemble_keeps_bare_and_concatenates_base_tail(self):
        if not dosimetry._has_perelem_kernel():
            self.skipTest("aluminium per-element kernel not present")
        from lunarsim.kernel_gen import config
        Al = dosimetry._load_gcr_thinwall_kernel_perelem()
        organs = [o for o, _ in config.organs_from_reference()]
        anchors = self.h.anchors_for("evasuit")

        def fake(comp, val):
            return {"species": {
                n: {"nodes_pernuc_mev": list(s["nodes_pernuc_mev"]),
                    "R": {o: {"D": [val] * len(s["nodes_pernuc_mev"]),
                              "I": [val] * len(s["nodes_pernuc_mev"])} for o in organs},
                    "Rsem": {o: {"D": [0.0] * len(s["nodes_pernuc_mev"]),
                                 "I": [0.0] * len(s["nodes_pernuc_mev"])} for o in organs}}
                for n, s in config.species_for(comp).items()}}

        built = {a.wall_gcm2: {"base": (fake("perelement", 1.0), 4),
                               "tail": (fake("perelement_tail", 2.0), 4)} for a in anchors}
        K = self.h.assemble(Al, "evasuit", built, anchors)
        self.assertEqual([p["wall_gcm2"] for p in K["points"]], [0.0, 0.5, 1.0])
        bare_al = next(p for p in Al["points"] if p["wall_gcm2"] == 0.0)
        self.assertEqual(K["points"][0]["species"], bare_al["species"])
        h = K["points"][1]["species"]["H"]
        n_base = len(config.species_for("perelement")["H"]["nodes_pernuc_mev"])
        self.assertEqual(h["R"]["skin"]["D"][:n_base], [1.0] * n_base)
        self.assertEqual(set(h["R"]["skin"]["D"][n_base:]), {2.0})
        self.assertEqual(K["meta"]["cal_material"], "evasuit")
        self.assertNotIn("anchor50_spot45", K["meta"])
        # Al kernel untouched (deepcopy)
        self.assertEqual(Al["meta"]["cal_material"], "aluminium")

    def test_emit_writes_runs_and_resumable_runner(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with mock.patch.object(self.h, "ANCHORS",
                                   {"evasuit": (self.h.Anchor(0.5, 22.0, 1, 1),)}):
                n = self.h.emit("evasuit", out)
            self.assertEqual(n, 62 + 20)
            man = json.loads((out / "w0.5_base" / "manifest.json").read_text())
            self.assertEqual(man["composition"], "perelement")
            self.assertEqual(len(man["runs"]), 62)
            # base and tail share run names (node index restarts), hence separate dirs;
            # the same name must carry a different (tail) energy
            name = man["runs"][0]["name"]
            base = (out / "w0.5_base" / "runs" / name / "run.txt").read_text()
            tail = (out / "w0.5_tail" / "runs" / name / "run.txt").read_text()
            self.assertNotEqual(base, tail)
            script = (out / "run_all.sh").read_text()
            self.assertIn("w0.5_base w0.5_tail", script)
            self.assertIn("xargs", script)

    def test_runner_executes_and_skips_finished_runs(self):
        """Run the generated run_all.sh under bash (set -u) with a fake TOPAS: it must
        launch every unfinished run exactly once and skip one that has its first CSV."""
        import os
        import shutil
        import subprocess
        from lunarsim.kernel_gen import config, templates
        if shutil.which("bash") is None:
            self.skipTest("bash not available")
        f0, _ = templates.scorer_csv_names(config.organs_from_reference()[0][0])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "batch"
            with mock.patch.object(self.h, "ANCHORS",
                                   {"evasuit": (self.h.Anchor(0.5, 22.0, 1, 1),)}):
                n = self.h.emit("evasuit", out)
            done = sorted((out / "w0.5_base" / "runs").iterdir())[0]
            (done / f"{f0}.csv").write_text("x\n")
            fake = Path(d) / "fake_topas"
            fake.write_text('#!/usr/bin/env bash\ntouch ran.marker\n')
            fake.chmod(0o755)
            env = dict(os.environ, TOPAS=str(fake), NPROC="4", TOPAS_G4_DATA_DIR=d)
            p = subprocess.run(["bash", str(out / "run_all.sh")], env=env,
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertNotIn("unbound", p.stderr)
            self.assertIn(f"running {n - 1} TOPAS jobs", p.stdout)
            ran = list(out.glob("*/runs/*/ran.marker"))
            self.assertEqual(len(ran), n - 1)
            self.assertFalse((done / "ran.marker").exists())


if __name__ == "__main__":
    unittest.main()


class WaterDispatchGate(unittest.TestCase):
    """Water is wired into the tables but file-gated: no file -> aluminium fold."""

    def test_water_absent_folds_on_aluminium(self):
        self.assertIn("water", dosimetry._GCR_THINWALL_KERNEL_PERELEM_MATERIAL)
        self.assertIn("water", dosimetry._SPE_DEPTH_KERNEL_MATERIAL)
        spec = HabitatSpec(name="w", shape="dome", inner_radius_cm=750.0,
                           walls=[WallLayer("water", 10.0)])
        absent = dict(dosimetry._GCR_THINWALL_KERNEL_PERELEM_MATERIAL,
                      water=Path("/nonexistent/water.json"))
        with mock.patch.object(dosimetry, "_GCR_THINWALL_KERNEL_PERELEM_MATERIAL", absent), \
                mock.patch.dict(dosimetry._SPE_DEPTH_KERNEL_MATERIAL,
                                {"water": Path("/nonexistent/spe_water.json")}), \
                dosimetry.use_model(_pe_model()):
            self.assertEqual(dosimetry._gcr_fold_material(spec), "aluminium")
            self.assertEqual(dosimetry._spe_kernel_material(spec), "aluminium")
