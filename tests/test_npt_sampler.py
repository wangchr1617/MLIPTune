import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.units import GPa

from matris_workflow.manifest import write_geometry
from matris_workflow.samplers import md_trajectory_settings, md_windows, parallel_md


class ElasticVolume(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, volume0, *, spike_after=None):
        super().__init__()
        self.volume0 = volume0
        self.spike_after = spike_after
        self.volumes = []

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        volume = atoms.get_volume()
        self.volumes.append(volume)
        strain = (volume - self.volume0) / self.volume0
        bulk_eV_A3 = 80 * GPa
        pressure = -bulk_eV_A3 * strain
        if self.spike_after is not None and len(self.volumes) > self.spike_after:
            pressure = 200 * GPa
        self.results = {
            "energy": .5 * bulk_eV_A3 * self.volume0 * strain ** 2,
            "forces": np.zeros((len(atoms), 3)),
            "stress": np.array([-pressure, -pressure, -pressure, 0., 0., 0.]),
        }


class NPTSamplingTests(unittest.TestCase):
    def setUp(self):
        self.seed = bulk("Si", "diamond", a=5.43)
        self.volume = self.seed.get_volume()
        self.settings = {"ensemble": "npt", "steps": 8, "sample_every": 4, "pressure_GPa": 2.,
                         "timestep_fs": .5, "barostat_damping_fs": 40.,
                         "thermostat_damping_fs": 20.}

    def test_state_and_thermodynamics_restart_from_non_triangular_cell(self):
        frames, continuous = md_windows(self.seed, ElasticVolume(self.volume), self.settings, velocity_seed=923)
        half = self.settings | {"steps": 4}
        _, first = md_windows(self.seed, ElasticVolume(self.volume), half, velocity_seed=923)
        _, second = md_windows(self.seed, ElasticVolume(self.volume), half, initial=first["end"])
        self.assertEqual(continuous["end"], second["end"])
        self.assertEqual(first["end"], second["start"])
        self.assertIn("rng_state", second["end"])
        self.assertIn("npt_state", second["end"])
        np.testing.assert_array_equal(frames[-1][0].cell, continuous["end"]["cell_A"])
        self.assertEqual(continuous["thermodynamics"], first["thermodynamics"] + second["thermodynamics"][1:])
        self.assertNotEqual(continuous["thermodynamics"][-1]["volume_A3"], self.volume)
        self.assertEqual(continuous["thermodynamics"][-1]["time_fs"], 4.)

    def test_pressure_stop_keeps_last_safe_frame_and_cell(self):
        frames, trace = md_windows(self.seed, ElasticVolume(self.volume, spike_after=2),
                                  self.settings, velocity_seed=923)
        self.assertEqual(trace["termination"]["reason"], "pressure_limit")
        self.assertEqual(trace["termination"]["step"], 2)
        self.assertEqual(trace["termination"]["last_safe_step"], 1)
        self.assertEqual(trace["termination"]["limit_GPa"], 50.)
        self.assertEqual([metadata["md_step"] for _, metadata in frames], [1])
        np.testing.assert_array_equal(frames[-1][0].cell, trace["end"]["cell_A"])
        self.assertEqual(trace["thermodynamics"][-1]["step"], 1)

    def test_collapsed_cell_is_stopped_before_model_evaluation(self):
        model = ElasticVolume(self.volume)
        settings = self.settings | {"barostat_damping_fs": 2., "pressure_GPa": 1000.}
        frames, trace = md_windows(self.seed, model, settings, velocity_seed=923)
        self.assertEqual(trace["termination"]["reason"], "volume_limit")
        self.assertEqual(trace["termination"]["step"], 1)
        self.assertEqual(trace["termination"]["last_safe_step"], 0)
        self.assertEqual(model.volumes, [self.volume])
        self.assertEqual([metadata["md_step"] for _, metadata in frames], [0])

    def test_npt_checks_periodicity_and_stress_capability(self):
        self.seed.pbc[2] = False
        with self.assertRaisesRegex(ValueError, "three-dimensional"):
            md_windows(self.seed, ElasticVolume(self.volume), self.settings, velocity_seed=923)
        self.seed.pbc[2] = True
        model = ElasticVolume(self.volume)
        model.implemented_properties = ["energy", "forces"]
        with self.assertRaisesRegex(ValueError, "supports stress"):
            md_windows(self.seed, model, self.settings, velocity_seed=923)

    def test_npt_restart_rejects_changed_parameters_or_inconsistent_cell(self):
        _, trace = md_windows(self.seed, ElasticVolume(self.volume), self.settings, velocity_seed=923)
        with self.assertRaisesRegex(ValueError, "unchanged integrator parameters"):
            md_windows(self.seed, ElasticVolume(self.volume), self.settings | {"pressure_GPa": 3.},
                       initial=trace["end"])
        initial = trace["end"] | {"cell_A": self.seed.cell[:].tolist()}
        with self.assertRaisesRegex(ValueError, "does not match"):
            md_windows(self.seed, ElasticVolume(self.volume), self.settings, initial=initial)

    def test_iterative_sampling_accepts_multiple_branches(self):
        settings = self.settings | {"rounds": 2, "workers": 2}
        branches = [{"id": "cool", "velocity_seed": 11, "temperature_K": 150},
                    {"id": "warm", "velocity_seed": 13, "temperature_K": 300}]
        md_trajectory_settings("iterative_md", settings, branches)
        branches[0]["steps"] = 2
        with self.assertRaisesRegex(ValueError, "steps and sample_every"):
            md_trajectory_settings("iterative_md", settings, branches)

    def test_stopped_branch_does_not_discard_healthy_branch_frames(self):
        self.seed.new_array("atom_id", np.arange(1, len(self.seed) + 1))
        unsafe = ElasticVolume(self.volume, spike_after=2)
        healthy = ElasticVolume(self.volume)
        with TemporaryDirectory() as directory:
            seed = Path(directory) / "seed.extxyz"
            write_geometry(seed, self.seed)
            jobs = [("matris", None, {"task": "ef"}, seed, self.settings,
                     {"id": "cool", "velocity_seed": 11, "temperature_K": 150}),
                    ("matris", None, {"task": "ef"}, seed, self.settings,
                     {"id": "warm", "velocity_seed": 13, "temperature_K": 300})]
            with patch("matris_workflow.training.build_calculator", side_effect=[unsafe, healthy]) as build:
                stopped, completed = parallel_md(jobs, workers=1)
        self.assertEqual([call.args[-1]["task"] for call in build.call_args_list], ["efs", "efs"])
        self.assertEqual(stopped[2]["termination"]["status"], "stopped")
        self.assertEqual(completed[2]["termination"]["status"], "completed")
        self.assertEqual((stopped[2]["temperature_K"], completed[2]["temperature_K"]), (150, 300))
        self.assertTrue(stopped[1])
        self.assertEqual([row["md_step"] for _, row in completed[1]], [4, 8])


if __name__ == "__main__":
    unittest.main()
