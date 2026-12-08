import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from matris_workflow.hpc import write_script
from matris_workflow.manifest import file_map, save


class LabelScriptTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.root = Path(temp)
        self.bundle = self.root / "portable pack" / "label-pack"
        for case in ("si-000", "si-001"):
            directory = self.bundle / "cases" / case
            directory.mkdir(parents=True)
            (directory / "input.inp").write_text("CP2K input\n")
        (self.bundle / "assets").mkdir()
        (self.bundle / "assets" / "reference.dat").write_text("CP2K asset\n")
        (self.bundle / "case-list.txt").write_text("si-000\nsi-001\n")
        (self.bundle / "run_case.sh").write_text(
            'printf "%s\\n" "$1" "$2" "$3" "$OMP_NUM_THREADS"\n')
        self.report = {"mode": "real", "jobs": [{"id": "si-000"}, {"id": "si-001"}]}
        self._freeze()

    def _freeze(self):
        save(self.bundle / "report.json", self.report)
        save(self.bundle / "receipt.json", {"schema_version": 1, "files": file_map(self.bundle)})

    def test_scripts_are_portable_and_select_the_scheduler_array_member(self):
        for scheduler, variable, directory_var, directive in (
            ("torque", "PBS_ARRAYID", "PBS_O_WORKDIR", "#PBS -t 1-2"),
            ("pbs", "PBS_ARRAY_INDEX", "PBS_O_WORKDIR", "#PBS -J 1-2"),
            ("slurm", "SLURM_ARRAY_TASK_ID", "SLURM_SUBMIT_DIR", "#SBATCH --array=1-2"),
        ):
            with self.subTest(scheduler=scheduler, variable=variable):
                script = self.root / "jobs" / f"{variable}.sh"
                self.assertEqual(write_script(self.bundle, scheduler, script, cpus=3,
                                              executable="/site/bin/cp2k wrapper",
                                              results="labeled results"), script)
                self.assertIn(directive, script.read_text())
                subprocess.run(["sh", "-n", script], check=True)
                env = {**os.environ, variable: "2", directory_var: str(script.parent)}
                result = subprocess.run(["sh", script], env=env, cwd="/", check=True,
                                        capture_output=True, text=True)
                self.assertEqual(result.stdout.splitlines(),
                                 ["si-001", f"{script.parent}/labeled results",
                                  "/site/bin/cp2k wrapper", "3"])
                env[variable] = "3"
                failed = subprocess.run(["sh", script], env=env, capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn("outside", failed.stderr)

    def test_frozen_pack_and_directives_are_validated(self):
        script = self.root / "labels.sh"
        for options, diagnostic in (
            ({"walltime": "1:00:00\n#SBATCH --test"}, "walltime"),
            ({"job_name": "a;exit"}, "job name"),
            ({"cpus": 0}, "CPUs"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, diagnostic):
                write_script(self.bundle, "slurm", script, **options)
        with self.assertRaisesRegex(ValueError, "outside"):
            write_script(self.bundle, "slurm", self.bundle / "labels.sh")
        with self.assertRaisesRegex(ValueError, "outside"):
            write_script(self.bundle, "slurm", script, results=str(self.bundle / "labels"))
        write_script(self.bundle, "pbs", script)
        with self.assertRaisesRegex(ValueError, "exists"):
            write_script(self.bundle, "pbs", script)
        self.report["mode"] = "replay"
        self._freeze()
        with self.assertRaisesRegex(ValueError, "real CP2K"):
            write_script(self.bundle, "pbs", self.root / "replay.sh")
        self.report["mode"] = "real"
        self._freeze()
        (self.bundle / "case-list.txt").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "Frozen artifacts"):
            write_script(self.bundle, "pbs", self.root / "changed.sh")

    def test_single_case_uses_a_regular_batch_job(self):
        (self.bundle / "case-list.txt").write_text("si-000\n")
        self.report["jobs"].pop()
        self._freeze()
        script = self.root / "single.sh"
        write_script(self.bundle, "pbs", script)
        self.assertNotIn("#PBS -J", script.read_text())
        result = subprocess.run(["sh", script], cwd=self.root, check=True,
                                capture_output=True, text=True)
        self.assertEqual(result.stdout.splitlines()[0], "si-000")
