import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ase import Atoms
from ase.io import read, write
import numpy as np

from matris_workflow.manifest import digest
from mlip_tune import TrustPolicy, integration


def fixture(folder):
    path = Path(folder) / "cell.extxyz"
    atoms = Atoms("Li2O", positions=[[.1, .2, .3], [2.2, 1.3, .2], [4.1, 3.2, 3.3]], cell=[7]*3, pbc=True)
    write(path, atoms)
    return dict(structure=str(path), model={"backend": "replay"}, seeds=[65], timestep_fs=.2,
                temperatures_K=[350.], analysis={"species": "Li"}, sample_every=2)


class Dynamics(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.config = fixture(self.base)

    def test_short_ensemble_probe_has_no_production_or_implicit_stress_authority(self):
        from ase.calculators.lj import LennardJones
        atoms = read(self.config["structure"])
        calc = LennardJones(epsilon=.01, sigma=1., rc=3.)
        with self.assertRaises(ValueError):
            integration.probe_ensemble(atoms, calc, "npt")
        for ensemble in ("nve", "nvt", "npt"):
            result = integration.probe_ensemble(atoms, calc, ensemble, stress_checked=True)
            self.assertEqual(result["ensemble"], ensemble)
            self.assertEqual(result["steps"], 10)
            self.assertTrue(result["completed"])
            self.assertNotIn("verified", result)
            self.assertNotIn("diffusion", result)
        with self.assertRaises(ValueError):
            integration.probe_ensemble(atoms, calc, "other")

    def test_complete_restarts_match_trajectory_thermo_and_state(self):
        for ensemble in ("nve", "nvt", "npt"):
            with self.subTest(ensemble=ensemble):
                config = dict(self.config, stages=[dict(ensemble=ensemble, steps=18)])
                one, two = (self.base / (ensemble + part) for part in ("whole", "split"))
                entire = integration.run_mlmd(config, one)
                paused = integration.run_mlmd(config, two, max_steps=7)
                self.assertEqual(paused["status"], "paused")
                final = integration.run_mlmd(config, two, resume=True)
                self.assertEqual(entire, final)
                self.assertEqual(final["status"], "completed")
                for name in ("trajectory.extxyz", "thermo.csv", "checkpoint.json", "receipt.json",
                             "mlmd_summary.json", "manifest.json"):
                    self.assertEqual((one / name).read_bytes(), (two / name).read_bytes(), name)
                state = json.loads((one / "checkpoint.json").read_bytes())["state"]["last"]
                self.assertIn("momenta", state)
                if ensemble != "nve":
                    self.assertIn("rng_state", state)
                if ensemble == "npt":
                    self.assertIn("barostat_momenta", state["npt_state"])
                if ensemble == "nve":
                    self.assertIn("max_energy_drift_eV_atom_ps", final["segments"][0])

    def test_multitemperature_density_equilibration_and_fixed_production_cells(self):
        c = dict(self.config, temperatures_K=[300, 450], seeds=[13, 87],
                 equilibration_steps=8, production_steps=12, checkpoint_every=4)
        folder = self.base / "scan"
        integration.run_mlmd(c, folder, max_steps=8)
        report = integration.run_mlmd(c, folder, resume=True)
        self.assertEqual(report["status"], "completed")
        self.assertEqual([s["ensemble"] for s in report["segments"]], ["relax","npt","nvt"]*4)
        frames = read(folder / "trajectory.extxyz", ":")
        self.assertEqual(len(frames), 4 * (5+7))
        for branch in range(4):
            branch_frames = [a for a in frames if a.info["branch"] == branch]
            self.assertEqual(len(branch_frames), 12)
            for a in branch_frames:
                self.assertTrue(a.pbc.all())
                self.assertIn("unwrapped_A", a.arrays)
                np.testing.assert_array_equal(a.arrays["id"], [1, 2, 3])
                if a.info["role"] == "production":
                    np.testing.assert_array_equal(a.cell, branch_frames[4].cell)
        with (folder / "thermo.csv").open() as fh:
            self.assertEqual(len(list(csv.DictReader(fh))), len(frames))
        for r in report["transport"]:
            self.assertEqual(r["status"], "insufficient_sampling")
            self.assertIn("msd_A2", r)
            self.assertNotIn("D_m2_s", r)
        self.assertNotIn("sigma_300K", report)
        self.assertTrue(report["synthetic"])
        manifest = json.loads((folder / "manifest.json").read_bytes())
        for name, pin in manifest["files"].items():
            self.assertEqual(digest(folder / name), pin)

    def test_bad_restart_and_modified_outputs_are_rejected(self):
        config = dict(self.config, stages=[dict(ensemble="nvt", steps=14)])
        directory = self.base / "split"
        integration.run_mlmd(config, directory, max_steps=6)
        with self.assertRaisesRegex(ValueError, "identity"):
            integration.run_mlmd(dict(config, seeds=[92]), directory, resume=True)
        path = directory / "thermo.csv"
        content = path.read_bytes()
        path.write_bytes(b"!" + content[1:])
        with self.assertRaisesRegex(ValueError, "thermo.csv"):
            integration.run_mlmd(config, directory, resume=True)
        self.assertEqual(path.read_bytes(), b"!" + content[1:])

    def test_capabilities_are_bound_to_model_element_stress_and_scope(self):
        weight = self.base / "model.pth"
        weight.write_bytes(b"model")
        config = dict(self.config, model=dict(backend="sevennet", weights=str(weight), task="efs", device="cpu"),
                      equilibration_steps=6, production_steps=8)
        qualification = dict(model_sha256=digest(weight), backend="sevennet", properties=["energy","forces"],
                             elements=["Li","O"], ensembles=["nvt"], engine="mliptune_mlmd", interface="ase",
                             temperature_K=[10.,300.], pressure_GPa=[-1.,1.])
        with TrustPolicy(model_sha256=digest(weight)).activate():
            for bad, detail in (({}, "qualification"), (dict(qualification, backend="mace"), "backend"),
                                (dict(qualification, elements=["Li"]), "O"), (qualification, "NPT"),
                                (dict(qualification, model_sha256="a"*64), "SHA"),
                                (dict(qualification, engine="lammps"), "engine")):
                with self.subTest(case=detail), self.assertRaisesRegex(ValueError, detail):
                    integration.check_mlmd(config, qualification=bad)
            proof = dict(qualification, ensembles=["nvt","npt"], properties=["energy","forces","stress"])
            multi = dict(config, model=dict(config["model"], modal="PBE"))
            mf_proof = dict(proof, modal="PBE")
            for test, token in [(config, mf_proof), (multi, proof), (multi, dict(mf_proof, modal="R2SCAN"))]:
                with self.assertRaisesRegex(ValueError, "modal"):
                    integration.check_mlmd(test, qualification=token)
            self.assertNotEqual(integration.check_mlmd(multi, qualification=mf_proof)["identity_sha256"],
                                integration.check_mlmd(config, qualification=proof)["identity_sha256"])
            checked = integration.check_mlmd(config, qualification=proof)
            self.assertIn("temperature_outside_validation", checked["warnings"])
            with self.assertRaisesRegex(ValueError, "qualification"):
                integration.check_mlmd(dict(config, qualification=proof))
            with self.assertRaisesRegex(ValueError, "efs"):
                integration.check_mlmd(dict(config, model=dict(config["model"], task="ef")), qualification=proof)

    def test_committee_outliers_are_archived_and_not_called_prediction_errors(self):
        from ase.calculators.lj import LennardJones
        first, second = self.base / "a.model", self.base / "b.model"
        first.write_bytes(b"a")
        second.write_bytes(b"b")
        settings = [dict(backend="mace", weights=str(w), device="cpu", head="leaf") for w in (first, second)]
        proof = dict(backend="mace", model_sha256=digest(first), head="leaf", properties=["energy","forces"],
                     elements=["Li","O"], ensembles=["nvt"], engine="mliptune_mlmd", interface="ase")
        config = dict(self.config, model=settings[0], committee=settings[1:], disagreement_eV_A=1.e-10,
                      stages=[{"ensemble":"nvt", "steps":6}])
        out = self.base / "outlier"
        grants = {str(w): digest(w) for w in (first, second)}
        with TrustPolicy(artifacts=grants).activate(), patch("matris_workflow.mlmd.build_calculator",
                  side_effect=[LennardJones(epsilon=.1), LennardJones(epsilon=.2)]):
            result = integration.run_mlmd(config, out, qualification=proof)
        self.assertIn("committee_extrapolation", result["warnings"])
        self.assertGreater(result["outlier_count"], 0)
        self.assertEqual(len(read(out / "extrapolation.extxyz", ":")), result["outlier_count"])
        self.assertNotIn("prediction_error", json.dumps(result))
        self.assertEqual(json.loads((out / "receipt.json").read_text())["model_sha256"], digest(first))

    def test_stopped_run_does_not_publish_diffusion(self):
        config = dict(self.config, stages=[dict(ensemble="nve", steps=8, min_distance_A=3.6)])
        out = integration.run_mlmd(config, self.base / "unsafe")
        self.assertEqual(out["status"], "stopped")
        self.assertEqual(out["termination"]["reason"], "minimum_distance")
        self.assertEqual(out["transport"], [])


def test_single_temperature_warmup_and_production_both_must_be_stable():
    from matris_workflow.mlmd import _analyze

    rng = np.random.default_rng(25)
    atoms = Atoms("Li8O8", cell=[50]*3, pbc=True)
    displacements = rng.normal(0, 0.2, size=(1201, len(atoms), 3))
    displacements[:, 8:] = -displacements[:, :8] * 6.94 / 15.999
    coords = displacements.cumsum(axis=0)
    stages = [dict(ensemble="nvt", role="production", steps=12000, timestep_fs=1.)]
    protocol = dict(branches=[dict(seed=1, temperature_K=300.)], stages=stages)
    segment = dict(branch=0, ensemble="nvt", role="production", equilibrium_check=True)
    warmup = dict(branch=0, role="equilibration", ensemble="npt", equilibrium_check=True)

    def run(segments, discard=0., initial=300.):
        def frames():
            for step, positions in enumerate(coords):
                atoms.info.update(role="production", branch=0, time_fs=10.*step,
                                  temperature_K=initial if step < 100 else 300.)
                atoms.arrays["unwrapped_A"] = positions
                yield atoms
        with patch("matris_workflow.mlmd.iread", return_value=frames()):
            record, = _analyze("unused", atoms, dict(species="Li", discard_fs=discard), protocol, segments)
        return record

    assert "D_m2_s" in run([warmup, segment])
    unstable = run([warmup, dict(segment, equilibrium_check=False)])
    assert unstable["status"] == "insufficient_sampling" and "D_m2_s" not in unstable
    assert "D_m2_s" not in run([segment])
    assert "D_m2_s" not in run([segment], 1000., 600.)
    assert "D_m2_s" in run([segment], 1000.)
    stages[0]["ensemble"] = "nve"
    assert "D_m2_s" in run([dict(segment, ensemble="nve")], 1000.)


def test_ensemble_range_warnings_do_not_borrow_other_temperature_evidence():
    from matris_workflow.md_protocol import _scope

    model = dict(backend="sevennet", task="efs", sha256="b"*64)
    proof = dict(backend="sevennet", model_sha256=model["sha256"], engine="mliptune_mlmd", interface="ase",
                 properties=["energy", "forces", "stress"], elements=["Li"], ensembles=["nvt", "npt"],
                 temperature_K=[300., 900.], pressure_GPa=[0., 0.],
                 temperature_by_ensemble_K={"npt": [300., 300.], "nvt": [300., 900.]})
    for ensemble in ("nvt", "npt"):
        warnings = []
        _scope(model, {"Li"}, [900.], [{"ensemble": ensemble}], proof, warnings)
        assert ("temperature_outside_validation" in warnings) == (ensemble == "npt")
