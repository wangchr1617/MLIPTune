import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from test_mlmd import fixture


class MLMDCLI(unittest.TestCase):
    def test_preflight_resume_and_doctor_do_not_require_training_packages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out = root / "example"
            path = root / "protocol.json"
            path.write_text(json.dumps(dict(fixture(root), stages=[dict(ensemble="nvt", steps=8)])))
            base = [sys.executable, "-m", "mlip_tune"]
            def run(*args):
                return json.loads(subprocess.check_output([*base, *args, "--config", path], text=True))
            self.assertEqual(run("doctor")["backend"], "replay")
            self.assertEqual(run("check")["passed"], True)
            self.assertEqual(run("mlmd", "--check")["backend"], "replay")
            self.assertFalse(out.exists())
            self.assertEqual(run("mlmd", "--output", out, "--max-steps", "3")["status"], "paused")
            self.assertEqual(run("mlmd", "--output", out, "--resume")["status"], "completed")
