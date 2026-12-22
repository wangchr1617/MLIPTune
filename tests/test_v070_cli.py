"""Exercise the CLI through its existing dispatch and output boundaries."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from matris_workflow.cli import TASKS, main, parser
from matris_workflow.cli_text import render
from matris_workflow.manifest import canonical
from mlip_tune import Run, __version__, make_example


class Terminal(StringIO):
    """Capture real printer output with controllable TTY detection."""

    def isatty(self) -> bool:
        return True


def invoke(*args: str, tty: bool = False) -> tuple[int, str, str]:
    stdout, stderr = Terminal() if tty else StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            code = main(args)
        except SystemExit as error:
            code = error.code
    return code, stdout.getvalue(), stderr.getvalue()


class ModernCLITests(unittest.TestCase):
    def test_version_aliases_and_grouped_help(self):
        for flag in ("--version", "-V"):
            self.assertEqual(invoke(flag), (0, f"mlip-tune {__version__}\n", ""))
        for argv, heading in ((("prepare",), "Data splits"),
                              (("label", "script"), "Scheduler resources"),
                              (("plot", "diagnostics"), "Diagnostic selection"),
                              (("run",), "Workflow handoffs")):
            code, output, error = invoke(*argv, "--help")
            self.assertEqual((code, error), (0, ""))
            self.assertIn(heading + ":", output)
            self.assertGreaterEqual(output.count("  mlip-tune "), 2)

    def test_auto_and_explicit_formats_preserve_status_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Run.initialize(make_example(Path(folder) / "demo"), Path(folder) / "a run")
            action = ("status", "--run", str(run.root))
            expected = canonical(run.status()).decode()
            for args, tty in ((action, False), (("--json", *action), True),
                              ((*action, "--json"), True), ((*action, "--format", "json"), True),
                              (("--format=json", *action), True), (("--json", "-task", "103", *action[1:]), True)):
                with self.subTest(args=args, tty=tty):
                    self.assertEqual(invoke(*args, tty=tty), (0, expected, ""))
            for args, tty in ((action, True), (("--text", *action), False),
                              ((*action, "--text"), False), (("--json", *action, "--text"), True)):
                with self.subTest(args=args, tty=tty):
                    code, output, error = invoke(*args, tty=tty)
                    self.assertEqual((code, error), (0, ""))
                    self.assertIn("Next step", output)
                    self.assertIn("mlip-tune run --run", output)
                    self.assertIn(f"'{run.root}'", output)
                    self.assertIn("[ ]", output)

    def test_format_is_recognized_at_each_nested_parser(self):
        args = "--bundle pack --scheduler pbs --output job.pbs".split()
        for command in (["--text", "label", "script"], ["label", "--text", "script"],
                        ["label", "script", "--text"]):
            self.assertEqual(parser().parse_args([*command, *args]).output_format, "text")
        with patch("matris_workflow.cli.dispatch", return_value={"script": "job.pbs"}) as dispatch:
            self.assertEqual(invoke("label", "script", *args, "--json", tty=True)[1],
                             canonical({"script": "job.pbs"}).decode())
            dispatch.assert_called_once()

    def test_check_reports_structured_errors_and_nonzero_status(self):
        with tempfile.TemporaryDirectory() as folder:
            path = make_example(Path(folder) / "demo")
            source = path.read_text()
            path.write_text(source.replace("label_budget", "label_buget").split("[gates]")[0])
            code, output, error = invoke("check", "--config", str(path), "--json")
            self.assertEqual((code, error), (2, ""))
            data = json.loads(output)
            self.assertFalse(data["passed"])
            self.assertIn("label_budget", output)
            self.assertIn("gates", output)
            code, output, _ = invoke("--text", "check", "--config", str(path))
            self.assertEqual(code, 2)
            self.assertIn("label_buget", output)
            self.assertIn("mlip-tune check --config", output)

    def test_missing_key_and_real_execution_explain_recovery(self):
        with patch("matris_workflow.cli.dispatch", side_effect=KeyError("gates")):
            code, output, error = invoke("init", "--config", "project.toml", "--run", "run")
        self.assertEqual((code, output), (2, ""))
        self.assertIn("project.toml", error)
        self.assertIn("gates", error)
        self.assertIn("mlip-tune check --config", error)
        with patch("matris_workflow.cli.dispatch", side_effect=ValueError("Real training requires explicit execute=True")):
            code, _, error = invoke("train", "--run", "my run")
        self.assertEqual(code, 2)
        self.assertIn("mlip-tune train --run 'my run' --execute", error)

    def test_text_renders_gate_metrics_warnings_and_sealed_handoff(self):
        args = parser().parse_args(["summary", "--run", "my run"])
        data = {
            "next": "review_validation", "requires_evaluation_root": True, "backend": "replay",
            "development": {"passed": True,
                            "metrics": {"max_force_mae_eV_A": .05, "max_pair_error_eV": .02}},
            "warnings": ["l2_sp_contribution_negligible"], "stages": {"train": True, "validate": False},
        }
        text = render(args, data)
        for expected in ("[x] train", "[ ] validate", "Force MAE (eV/Å)", "0.05",
                         "Relative energy (eV)", "0.02", "l2_sp_contribution_negligible", "Next step",
                         'mlip-tune validate --run \'my run\' --evaluation-root "$evaluation_root"'):
            self.assertIn(expected, text)

    def test_tasks_and_menu_include_new_commands_and_keep_ids(self):
        for code, expected in {"105": ("prepare",), "106": ("check",), "107": ("summary",),
                               "108": ("backends",), "404": ("label", "script"),
                               "703": ("plot", "diagnostics"), "401": ("label", "prepare")}.items():
            self.assertEqual(TASKS[code][1], expected)
        self.assertNotIn("CP2K", " ".join(TASKS[code][0] for code in ("401", "402", "403")))
        with patch("builtins.input", side_effect=["?", "0"]):
            code, output, _ = invoke("menu")
        self.assertEqual(code, 0)
        for name in ("prepare", "check", "summary", "label script", "backends", "plot diagnostics"):
            self.assertIn(name, output)
