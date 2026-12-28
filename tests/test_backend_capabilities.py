"""Capabilities are queryable without a training environment."""
import json
import subprocess
import sys
import unittest

from mlip_tune import integration


class Capabilities(unittest.TestCase):
    def test_declarations_are_detached_and_do_not_authorize_an_engine(self):
        spec = integration.backend_capabilities()
        self.assertEqual(spec["schema_version"], 1)
        self.assertEqual(spec["backends"]["mace"]["exports"], ["ase", "libtorch", "mliap"])
        self.assertEqual(spec["backends"]["matris"]["exports"], ["ase"])
        spec["backends"]["mace"]["profiles"].clear()
        self.assertIn("full", integration.backend_capabilities()["backends"]["mace"]["profiles"])
        self.assertNotIn("validated", spec["backends"]["mace"])

    def test_cpu_only_discovery(self):
        script = """import json,sys
from mlip_tune.integration import backend_capabilities
print(json.dumps(backend_capabilities()))
assert not {'torch','e3nn','mace','matris', 'sevenn'} & set(sys.modules)
"""
        msg = subprocess.check_output([sys.executable, "-c", script], text=True)
        self.assertEqual(json.loads(msg), integration.backend_capabilities())
