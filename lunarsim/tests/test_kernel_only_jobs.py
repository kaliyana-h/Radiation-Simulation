"""Thin-wall GCR jobs skip the flood Monte Carlo (review 2026-12-08 #4).

Below the thin-wall crossover the headline is the precomputed kernel fold and the
SPE gate is the precomputed SPE fold; both read only the design, so the flood MC
that used to run first (5-10 min) was discarded unread. These tests pin that a
thin job never calls the MC, finishes immediately, and still renders both gates
and a report; a thick job still goes to the MC."""
import os
import time
import unittest
from unittest import mock

from lunarsim import jobs
from lunarsim.spec import HabitatSpec, WallLayer, eva_suit_spec


def _thin():
    return HabitatSpec(name="thin", shape="dome", inner_radius_cm=300.0,
                       walls=[WallLayer("aluminium", 0.75)])        # 2.0 g/cm2


def _thick():
    return HabitatSpec(name="thick", shape="dome", inner_radius_cm=300.0,
                       walls=[WallLayer("aluminium", 20.0)])        # 54 g/cm2


def _wait(runner, jid, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = runner.get(jid)
        if job.status in (jobs.JobStatus.DONE, jobs.JobStatus.ERROR,
                          jobs.JobStatus.CANCELLED):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def _no_mc(*a, **k):
    raise AssertionError("Monte Carlo launched for a thin-wall design")


class KernelOnlyGate(unittest.TestCase):
    def _job(self, spec, **kw):
        return jobs.Job(id="x", spec=spec, tier=jobs.QUICK_LOOK, target_rel_err=0.1,
                        max_batches=8, **kw)

    def test_thin_composition_and_combined_apply(self):
        self.assertTrue(jobs.kernel_only_applies(self._job(_thin(), composition=True)))
        self.assertTrue(jobs.kernel_only_applies(self._job(eva_suit_spec(), composition=True)))

    def test_thick_runs_mc(self):
        self.assertFalse(jobs.kernel_only_applies(self._job(_thick(), composition=True)))

    def test_single_species_and_spe_only_jobs_untouched(self):
        self.assertFalse(jobs.kernel_only_applies(self._job(_thin())))

    def test_env_opt_out(self):
        with mock.patch.dict(os.environ, {"LUNARSIM_THINWALL_MC": "1"}):
            self.assertFalse(jobs.kernel_only_applies(self._job(_thin(), composition=True)))


class KernelOnlyRun(unittest.TestCase):
    def test_thin_job_finishes_without_mc(self):
        runner = jobs.LocalThreadRunner()
        with mock.patch.object(jobs, "run_composition", _no_mc), \
             mock.patch.object(jobs, "run_converged", _no_mc):
            jid = runner.submit(_thin(), composition=True)
            job = _wait(runner, jid)
        self.assertEqual(job.status, jobs.JobStatus.DONE)
        self.assertTrue(job.result.ok)
        self.assertTrue(job.result.kernel_only)
        self.assertIs(job.result.spec, job.spec)
        self.assertEqual(job.progress, 1.0)

    def test_thin_job_does_not_queue_behind_mc(self):
        runner = jobs.LocalThreadRunner(max_parallel=1)
        runner._slots.acquire()                      # a long MC job holds the slot
        try:
            with mock.patch.object(jobs, "run_composition", _no_mc):
                job = _wait(runner, runner.submit(_thin(), composition=True), timeout=5)
            self.assertEqual(job.status, jobs.JobStatus.DONE)
        finally:
            runner._slots.release()

    def test_gui_reports_lost_job(self):
        try:
            from lunarsim import gui
        except ImportError as e:
            self.skipTest(f"gui import: {e}")
        out = gui._poll(0, jid="gone1234")
        self.assertIn("no longer on the server", out[1])
        self.assertTrue(out[4])

    def test_gui_renders_both_gates_and_report(self):
        try:
            from lunarsim import gui
        except ImportError as e:                     # dash not installed
            self.skipTest(f"gui import: {e}")
        from lunarsim.bridge import WORST_CASE_SPE
        with mock.patch.object(jobs, "run_composition", _no_mc), \
             mock.patch.object(jobs, "run_converged", _no_mc):
            jid = gui.default_runner.submit(_thin(), combined=True, spe=WORST_CASE_SPE,
                                            composition=True)
            _wait(gui.default_runner, jid)
        bar, status, metrics, analysis, stop, report, overlay = gui._poll(0, jid=jid)
        self.assertTrue(stop)
        self.assertIn("no Monte Carlo", status)
        self.assertIsInstance(metrics, list)
        self.assertGreater(len(metrics), 2)
        self.assertIn("Gate 2", report)
        self.assertIn("kernel fold", report)
        self.assertNotIn("Statistics:", report)
        self.assertGreater(overlay["phantom"], 0)
        self.assertIsNone(overlay["skin"])


if __name__ == "__main__":
    unittest.main()
