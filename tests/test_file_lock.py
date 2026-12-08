import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from matris_workflow.file_lock import file_lock


class FileLockTests(unittest.TestCase):
    def test_competing_process_waits_and_lock_is_reusable(self):
        program = """
import sys
from pathlib import Path
from matris_workflow.file_lock import file_lock
lock, marker = map(Path, sys.argv[1:])
print("waiting", flush=True)
with file_lock(lock):
    marker.write_text("acquired", encoding="utf-8")
"""
        with TemporaryDirectory() as directory:
            lock = Path(directory) / ".lock"
            marker = lock.with_name("entered")
            child = None
            try:
                with file_lock(lock):
                    child = subprocess.Popen(
                        [sys.executable, "-c", program, str(lock), str(marker)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    )
                    self.assertEqual(child.stdout.readline().strip(), "waiting")
                    with self.assertRaises(subprocess.TimeoutExpired):
                        child.wait(timeout=0.15)
                    self.assertFalse(marker.exists())
                _, errors = child.communicate(timeout=10)
                self.assertEqual(child.returncode, 0, errors)
                self.assertEqual(marker.read_text(encoding="utf-8"), "acquired")
                with file_lock(lock):
                    self.assertTrue(lock.is_file())
            finally:
                if child is not None:
                    if child.poll() is None:
                        child.kill()
                    child.communicate()

    def test_exception_releases_lock(self):
        with TemporaryDirectory() as directory:
            lock = Path(directory) / ".lock"
            with self.assertRaisesRegex(RuntimeError, "body"):
                with file_lock(lock):
                    raise RuntimeError("body")
            with file_lock(lock):
                self.assertTrue(lock.exists())
