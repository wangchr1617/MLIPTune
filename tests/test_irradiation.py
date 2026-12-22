"""Synthetic analytic fixtures test the verifier, not a real potential's suitability."""
from hashlib import sha256
from itertools import combinations_with_replacement
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from ase import units
from ase.data import atomic_masses, atomic_numbers

import mlip_tune as api
from matris_workflow.manifest import canonical, digest, load, save

COLUMNS = "time_fs,r_A,pair_E_eV,kinetic_eV,delta_E_eV,v0_A_fs,v1_A_fs,F0_eV_A,F1_eV_A,p_total_ASE"


class IrradiationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        artifact = self.root / "candidate.pt"
        artifact.write_bytes(b"no model is deserialized")
        self.identity = dict(model_sha256="a"*64, artifact_sha256=digest(artifact), head="default",
                             dtype="float64", accelerator="kokkos", interface="mliap")
        self.manifest = self.root / "export_manifest.json"
        save(self.manifest, dict(schema_version=1, kind="mace_potential", **self.identity, artifact=artifact.name,
                                 cutoff_A=6., elements=["Si", "Ge", "Te"], md_validated=True,
                                 irradiation_validated=True, evidence={}))
        self.protocol = dict(protocol_id="analytic-v1", composition={"Si": 2, "Ge": 2},
                             distances_A=[.8, 1., 1.2, 1.4, 1.6, 1.8, 2.], transition_A=[1.6, 2.],
                             collision_energies_eV=[50.], dt_fs=[.1, .05], cell_A=[32., 40.],
                             r_start_A=2., observation_fs=[24., 26.],
                             tolerances=dict(energy_eV=.01, radial_force_eV_A=.01, derivative_eV_A=.01,
                                             r_min_A=.005, outward_crossing_fs=.05, peak_force_eV_A=.1,
                                             kinetic_eV=.01, drift_eV=.01),
                             md=dict(ensemble="nvt", duration_fs=2., timestep_fs=1., temperature_K=300.,
                                     temperature_tolerance_K=30., min_distance_A=1., max_force_eV_A=5.))
        self.curves = self.root / "curves.json"
        self.reference = self.root / "reference.json"
        self.evidence = self.root / "evidence.json"
        protocol_sha = sha256(canonical(self.protocol)).hexdigest()
        curves, reference, simulations = [], [], []
        for i, pair in enumerate(combinations_with_replacement(["Ge", "Si"], 2)):
            points = [dict(distance_A=r, energy_eV=50 * (2 - r)**2, radial_force_eV_A=100 * (2 - r))
                      for r in self.protocol["distances_A"]]
            curves.append(dict(elements=pair, points=[dict(p, derivative_force_eV_A=p["radial_force_eV_A"])
                                                      for p in points]))
            for cell, dt in ((32., .1), (32., .05), (40., .05)):
                # Closed-form head-on elastic collision with V=50*(2-r)^2 below 2 Å.
                m0, m1 = [atomic_masses[atomic_numbers[s]] for s in pair]
                omega = math.sqrt(100 * (1/m0 + 1/m1)) * units.fs
                t = np.arange(round(26 / dt) + 1) * dt
                t_return = math.pi / omega
                r = np.empty_like(t)
                velocity = np.empty_like(t)
                r[0], velocity[0] = 2., -omega
                for k in range(len(t) - 1):
                    acceleration = max(0., 2 - r[k]) * omega**2
                    r[k+1] = r[k] + velocity[k] * dt + .5 * acceleration * dt**2
                    velocity[k+1] = velocity[k] + .5 * dt * (acceleration + max(0., 2 - r[k+1]) * omega**2)
                f = np.maximum(0, 2 - r) * 100
                energy = .005 * f**2
                kinetic = (velocity / omega)**2 * 50
                table = np.stack([t, r, energy, kinetic, kinetic + energy - 50, -velocity*m1/(m0+m1),
                                  velocity*m0/(m0+m1), -f, f, 0*t], axis=1)
                path = self.root / f"collision-{i}-{dt}-{cell}.csv"
                np.savetxt(path, table, delimiter=",", header=COLUMNS, comments="")
                simulations.append(dict(elements=pair, energy_eV=50., dt_fs=dt, cell_A=cell,
                                        file=path.name, sha256=digest(path)))
            reference.append(dict(elements=pair, points=points, collisions=[
                dict(energy_eV=50., r_min_A=1., outward_crossing_fs=t_return, peak_force_eV_A=100., kinetic_eV=50.)]))
        save(self.curves, dict(kind="dimer_scan", schema_version=1, model_sha256="a"*64, head="default",
                              dtype="float64", composition=self.protocol["composition"], pairs=curves))
        save(self.reference, dict(kind="dimer_reference", schema_version=1, method="analytic elastic pair",
                                 protocol_sha256=protocol_sha, pairs=reference))
        save(self.evidence, dict(kind="mace_validation_evidence", schema_version=1, **self.identity,
                                protocol_sha256=protocol_sha, collisions=simulations,
                                curves={"file": self.curves.name, "sha256": digest(self.curves)},
                                reference={"file": self.reference.name, "sha256": digest(self.reference)},
                                md=dict(ensemble="nvt", time_fs=[0., 1., 2.], temperature_K=[295., 300., 305.],
                                        min_distance_A=[2.]*3, max_force_eV_A=[.5]*3, energy_eV=[1., 1.1, 1.2])))

    def review(self, **overrides):
        return api.validate_irradiation(self.manifest, **(dict(protocol=self.protocol, evidence=self.evidence,
                                           trusted_evidence_sha256=digest(self.evidence),
                                           trusted_reference_sha256=digest(self.reference)) | overrides))

    def test_complete_evidence_checks_all_pairs_and_returns_fresh_flags(self):
        accepted = self.review()
        self.assertIs(accepted["md_validated"], True)
        self.assertIs(accepted["irradiation_validated"], True, accepted["evidence"])
        self.assertEqual(accepted["evidence"]["composition"], self.protocol["composition"])
        self.assertEqual(accepted["evidence"]["distance_range_A"], [.8, 2.])
        self.assertEqual(accepted["evidence"]["energy_range_eV"], [50., 50.])
        self.assertEqual(load(self.manifest)["evidence"], {})

    def test_md_cell_claim_requires_matching_evidence(self):
        cell = [[10., 0., 0.], [0., 10., 0.], [0., 0., 10.]]
        self.protocol["md"]["cell_A"] = cell
        data = load(self.evidence)
        data["protocol_sha256"] = sha256(canonical(self.protocol)).hexdigest()
        save(self.evidence, data)
        self.assertFalse(self.review()["md_validated"])
        data["md"]["cell_A"] = cell[::-1]
        save(self.evidence, data)
        self.assertFalse(self.review()["md_validated"])
        data["md"]["cell_A"] = cell
        save(self.evidence, data)
        self.assertTrue(self.review()["md_validated"])

    def test_independent_validation_paths_and_no_self_certification(self):
        for option in (dict(evidence=None), dict(trusted_evidence_sha256=None),
                       dict(trusted_evidence_sha256="f"*64),
                       dict(protocol=self.protocol | {"composition": {"Si": 4}})):
            result = self.review(**option)
            self.assertFalse(result["irradiation_validated"])
            self.assertFalse(result["md_validated"])
        no_reference = self.review(trusted_reference_sha256=None)
        self.assertFalse(no_reference["irradiation_validated"])
        self.assertTrue(no_reference["md_validated"])
        save(self.evidence, load(self.evidence) | {"md": {"passed": True}})
        no_md = self.review()
        self.assertTrue(no_md["irradiation_validated"])
        self.assertFalse(no_md["md_validated"])

    def test_corrupt_or_incomplete_curve_does_not_pass_even_with_matching_digest(self):
        for change in ("missing_homo", "missing_hetero", "no_transition", "bad_force", "bad_energy", "wrong_head"):
            curves = load(self.curves)
            points = curves["pairs"][0]["points"]
            if change.startswith("missing"):
                del curves["pairs"][int(change == "missing_hetero")]
            elif change == "no_transition":
                points.pop()
            elif change == "wrong_head":
                curves["head"] = "other"
            else:
                points[0]["radial_force_eV_A" if change == "bad_force" else "energy_eV"] += .2
            bad = self.root / "bad.json"
            save(bad, curves)
            evidence = load(self.evidence)
            evidence["curves"] = {"file": bad.name, "sha256": digest(bad)}
            save(self.evidence, evidence)
            with self.subTest(change=change):
                self.assertFalse(self.review()["irradiation_validated"])

    def test_no_unmeasured_convergence_or_forged_trajectory(self):
        initial = load(self.evidence)
        for i in (0, 1, 2):
            save(self.evidence, initial | {"collisions": initial["collisions"][:i] + initial["collisions"][i+1:]})
            self.assertFalse(self.review()["irradiation_validated"])
        entry = initial["collisions"][0]
        path = self.root / entry["file"]
        original = path.read_bytes()
        for column, value in ((3, np.nan), (3, 50.), (1, .01), (7, .5)):
            path.write_bytes(original)
            table = np.loadtxt(path, delimiter=",", skiprows=1)
            table[2, column] += value
            if column == 7:
                table[2, 8] -= value
            np.savetxt(path, table, delimiter=",", header=COLUMNS, comments="")
            entry["sha256"] = digest(path)
            save(self.evidence, initial)
            self.assertFalse(self.review()["irradiation_validated"])

    @unittest.skipUnless(os.environ.get("MLIPTUNE_MACE_WEIGHT"), "real MACE model required")
    def test_real_si_scan_is_never_its_own_independent_reference(self):
        weight = os.environ["MLIPTUNE_MACE_WEIGHT"]
        result = api.scan_dimers(weight, composition={"Si": 64}, trusted_model_sha256=digest(weight),
                                 distances_A=[.55, .6, .8, 1., 1.2, 1.4, 1.6, 1.8, 2., 2.2, 2.4])
        self.assertFalse(result["irradiation_validated"])
        self.assertEqual(len(result["pairs"]), 1)
        points = result["pairs"][0]["points"]
        self.assertLess(max(abs(p["radial_force_eV_A"] - p["derivative_force_eV_A"]) for p in points), .01)
        if result["model_sha256"] == "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638":
            self.assertGreater(points[4]["radial_force_eV_A"], points[3]["radial_force_eV_A"])
            self.assertTrue(result["pairs"][0]["turnovers_A"])
        if directory := os.environ.get("MLIPTUNE_STRESS_REPORT"):
            save(Path(directory) / "mace-dimers.json", result)
