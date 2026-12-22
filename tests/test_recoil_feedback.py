"""Synthetic candidate transfer only: no reference labels, engines or potentials."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

import mlip_tune as mt
from mlip_tune.cli import main


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bundle = self.root / "bundle"
        self.bundle.mkdir()
        self.out = self.root / "quarantine"
        self.xyz = ('2\nLattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
                    'Si 0 0 0\nSi 7 0 0\n')
        self.row = dict(frame_index=0, source_frame=3, trajectory_sha256="a"*64, run_sha256="b"*64,
                        potential_sha256="c"*64, energy_eV=10., time_fs=.125, seed=12, direction=[1., 0., 0.],
                        reason="uncertain", uncertainty_eV_A=.2, min_distance_A=1.)
        self.xyz_path = self.bundle / "candidates.extxyz"
        self.manifest = self.bundle / "feedback.json"

    def bundle_of(self, rows, xyz=None, **changes):
        content = (xyz or self.xyz).encode()
        self.xyz_path.write_bytes(content)
        sidecar = dict(schema_version=1, kind="recoil_candidates", split="candidate",
                       dataset_sha256=hashlib.sha256(content).hexdigest(), frames=rows)
        self.manifest.write_text(json.dumps(sidecar | changes))
        return hashlib.sha256(self.manifest.read_bytes()).hexdigest()

    def test_cli_deduplicates_sites_without_losing_source_frames(self):
        alt = self.xyz.replace("Si 0 0 0\nSi 7 0 0", "Si -1 0 0\nSi 0 0 0")
        pin = self.bundle_of([self.row, self.row | dict(frame_index=1, source_frame=9, time_fs=1.)],
                             self.xyz + alt)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(["quarantine-feedback", str(self.bundle), "--output", str(self.out),
                                   "--manifest-sha256", pin, "--json"]), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["candidates"], 1)
        self.assertEqual(report["duplicates"], 1)
        review = json.loads((self.out / "review.json").read_text())
        self.assertEqual(review["status"], "review_required")
        self.assertEqual(review["manifest_sha256"], pin)
        self.assertEqual([r["source_frame"] for r in review["frames"]], [3, 9])
        self.assertEqual(review["frames"][1]["duplicate_of"], 0)
        self.assertEqual(review["frames"][0]["trajectory_id"], "a"*64)
        self.assertEqual(review["frames"][0]["batch_id"], "b"*64)
        for path in (self.xyz_path, self.out / "candidates.extxyz"):
            with self.assertRaisesRegex(ValueError, "review"):
                mt.prepare_project(self.root / "project", [path])
        with self.assertRaises(ValueError):
            mt.quarantine_feedback(self.bundle, self.out)

    def test_skewed_cell_and_duplicate_provenance(self):
        xyz = self.xyz.replace('0 8 0', '2 8 0').replace('7 0 0', '2 7 0')
        self.bundle_of([self.row], xyz)
        self.assertEqual(mt.quarantine_feedback(self.bundle, self.out)["candidates"], 1)
        for change in (dict(trajectory_sha256='f'*64), dict(source_frame=3), dict(time_fs=.125)):
            second = self.row | dict(frame_index=1, source_frame=4, time_fs=.25) | change
            self.bundle_of([self.row, second], xyz + xyz)
            with self.assertRaises(ValueError):
                mt.quarantine_feedback(self.bundle, self.root / "bad")

    def test_metadata_only_exclusions(self):
        self.bundle_of([self.row])
        mt.quarantine_feedback(self.bundle, self.out)
        record = json.loads((self.out / "review.json").read_text())["frames"][0]
        for field in ("trajectory_id", "geometry_id", "batch_id", "unordered_geometry_id"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Excluded"):
                mt.quarantine_feedback(self.bundle, self.root / "bad", exclude_sha256=[record[field]])
        self.assertFalse((self.root / "bad").exists())

    def test_excluded_trajectory_is_rejected_before_loading_geometry(self):
        self.bundle_of([self.row])
        self.xyz_path.rename(self.root / "unavailable")
        with self.assertRaisesRegex(ValueError, "Excluded feedback source"):
            mt.quarantine_feedback(self.bundle, self.out, exclude_sha256=[self.row["trajectory_sha256"]])

    def test_preserve_source_and_reject_ambiguous_keys(self):
        self.bundle_of([self.row])
        with self.assertRaises(ValueError):
            mt.quarantine_feedback(self.bundle, self.bundle / "review")
        self.manifest.write_text(self.manifest.read_text().replace('"frames":', '"frames": [], "frames":'))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            mt.quarantine_feedback(self.bundle, self.out)

    def test_oversize_frame_rejected_before_reading_rows(self):
        self.bundle_of([self.row], "4097" + self.xyz[1:])
        with self.assertRaisesRegex(ValueError, "4096"):
            mt.quarantine_feedback(self.bundle, self.out)

    def test_untrusted_and_partial_inputs(self):
        for change in (dict(reason="train"), dict(frame_index=False), dict(time_fs=float("nan")),
                       dict(seed=-1), dict(direction=[1, 1, 1]), dict(min_distance_A=7.),
                       dict(uncertainty_eV_A=None), dict(potential_sha256="x"*64), dict(energy_eV=-1)):
            self.bundle_of([self.row | change])
            with self.subTest(change=change), self.assertRaises(ValueError):
                mt.quarantine_feedback(self.bundle, self.out)
        for change in (dict(split="evaluation"), dict(labels=[]), dict(schema_version=True),
                       dict(dataset_sha256="f"*64)):
            self.bundle_of([self.row], **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                mt.quarantine_feedback(self.bundle, self.out)
        for xyz in (self.xyz+"\n2\n", self.xyz.replace('T T T', 'T T F'),
                    self.xyz.replace('pbc=', 'energy=0 pbc='), self.xyz.replace('7 0 0','7 0 0 1')):
            self.bundle_of([self.row], xyz)
            with self.assertRaises(ValueError):
                mt.quarantine_feedback(self.bundle, self.out)
        self.bundle_of([self.row])
        with self.assertRaises(ValueError):
            mt.quarantine_feedback(self.bundle, self.out, manifest_sha256="f"*64)
        self.xyz_path.rename(self.root / "file")
        self.xyz_path.symlink_to(self.root / "file")
        with self.assertRaises(ValueError):
            mt.quarantine_feedback(self.bundle, self.out)
        self.assertFalse(self.out.exists())
