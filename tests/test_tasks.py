import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from matris_workflow.cli import main


class NumberedTaskTests(unittest.TestCase):
    def test_menu_codes_are_unique_and_cli_help_uses_same_parser(self):
        menu = subprocess.check_output([sys.executable, "-m", "matris_workflow", "tasks"],
                                       text=True)
        rows = [line.split() for line in menu.splitlines() if line.strip() and line.split()[0].isdigit()]
        codes = [row[0] for row in rows]
        self.assertEqual(len(codes), len(set(codes)))
        self.assertIn("501", codes)
        help_text = subprocess.check_output([sys.executable, "-m", "matris_workflow",
                                             "-task", "601", "--help"], text=True)
        self.assertIn("--evaluation-root", help_text)
        self.assertIn("--execute", help_text)

    def test_numbered_workflow_including_handoff_and_training_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            def task(code, *flags):
                env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
                result = subprocess.run([sys.executable, "-m", "matris_workflow", "-task", str(code), *flags],
                                        cwd=folder, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                return json.loads(result.stdout)

            task(104, "demo")
            task(101, "--config", "demo/project.toml")
            task(102, "--config", "demo/project.toml", "--run", "run")
            task(201, "--run", "run")
            task(202, "--run", "run")
            task(203, "--run", "run", "--file", "run/propose/report.json")
            task(301, "--run", "run")
            self.assertEqual(len(task(302, "--run", "run")["frames"]), 3)
            task(401, "--run", "run")
            waiting = task(501, "--run", "run")
            self.assertFalse(waiting["ready"])
            self.assertEqual(len(waiting["pending_labels"]), 3)
            task(403, "--bundle", "run/label-pack", "--results", "results")
            task(402, "--run", "run", "--results", "results")
            preview = task(501, "--run", "run")
            self.assertTrue(preview["ready"])
            self.assertEqual(preview["frames"], 3)
            self.assertEqual(preview["energy_pairs"], 2)
            self.assertFalse((Path(folder) / "run" / "train").exists())
            self.assertTrue(task(502, "--run", "run")["admitted"])
            self.assertTrue(task(601, "--run", "run")["passed"])
            self.assertTrue(task(103, "--run", "run")["stages"]["validate"])

    def test_interactive_menu_dispatches_quoted_arguments_and_can_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            demo = str(Path(folder) / "with spaces")
            with patch("builtins.input", side_effect=["999", "104", f'"{demo}"', "0"]), \
                    patch("sys.stdout", new=io.StringIO()), patch("sys.stderr", new=io.StringIO()):
                self.assertEqual(main(["menu"]), 0)
            self.assertTrue((Path(demo) / "project.toml").is_file())

    def test_numbered_mode_retains_error_and_no_argument_pipe_does_not_wait(self):
        command = [sys.executable, "-m", "matris_workflow"]
        invalid = subprocess.run([*command, "-task", "999"], capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("999", invalid.stderr)
        output = subprocess.run(command, input="", capture_output=True, text=True, timeout=10)
        self.assertEqual(output.returncode, 0)
        self.assertIn("501", output.stdout)
