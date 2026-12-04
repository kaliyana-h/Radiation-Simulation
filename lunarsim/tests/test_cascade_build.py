"""Headless cascade run file (trajviz.build_cascade_run) is TOPAS-complete.

Regression: the cascade builder missed the per-run Ge/RegolithL*/Material
assignment added with the regolith-site knob, so TOPAS stopped with
"Unable to find Parameter name: Ge/RegolithL1/Material". Text-only check, no TOPAS."""
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from lunarsim import trajviz
from lunarsim.spec import REGOLITH_SITES, regolith_layer_materials
from lunarsim.tests.test_pipeline import _dome_spec


def _params(run_txt: Path) -> str:
    return run_txt.read_text() + "\n" + (run_txt.parent / "lunar_environment.txt").read_text()


def _no_comments(text: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


class CascadeRunFile(unittest.TestCase):
    def _build(self, spec):
        d = tempfile.mkdtemp()
        return trajviz.build_cascade_run(spec, d, n_histories=5)

    def test_every_component_has_a_material(self):
        for spec in (_dome_spec(), replace(_dome_spec(), burial_depth_cm=0.0)):
            text = _no_comments(_params(self._build(spec)))
            comps = set(re.findall(r"s:Ge/(\w+)/Type\s*=", text))
            mats = set(re.findall(r"s:Ge/(\w+)/Material\s*=", text))
            self.assertTrue({"RegolithL1", "RegolithL2", "RegolithL3"} <= comps)
            self.assertEqual(comps - mats, set(), spec)

    def test_site_materials_assigned_before_include(self):
        for site in REGOLITH_SITES:
            run = self._build(replace(_dome_spec(), regolith_site=site))
            text = run.read_text()
            inc = text.index("includeFile = lunar_environment.txt")
            for i, m in enumerate(regolith_layer_materials(site), 1):
                line = f's:Ge/RegolithL{i}/Material = "{m}"'
                self.assertEqual(text.count(line), 1, (site, line))
                self.assertLess(text.index(line), inc)


if __name__ == "__main__":
    unittest.main()
