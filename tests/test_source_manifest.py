"""The release manifest must also cover new source subpackages."""
from pathlib import Path
import hashlib
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReleaseManifest(unittest.TestCase):
    def test_sha256sums_includes_all_runtime_files(self):
        output = subprocess.check_output([sys.executable, ROOT / "tools/source_manifest.py"], text=True)
        manifest = {name: pin for pin, name in (line.split("  ") for line in output.splitlines())}
        expected = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for directory in ("mlip_tune", "matris_workflow")
                    for p in (ROOT / "src" / directory).rglob("*")
                    if p.suffix in (".py", ".inp", ".sh")}
        self.assertEqual(manifest, expected)
        self.assertEqual(list(manifest), sorted(manifest))
