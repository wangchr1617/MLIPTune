"""Coverage for periodic variable cells and the stress acceptance boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from ase.build import bulk

from matris_workflow import cp2k, diagnostics, iteration
from matris_workflow.example import reference
from matris_workflow.manifest import checked_label
from matris_workflow.recipes import periodic


def fixture(expand=1.0):
    atoms = bulk("Si", "diamond", a=5.43 * expand)
    atoms.new_array("atom_id", np.array([1, 2]))
    return atoms


class StressWorkflowTests(unittest.TestCase):
    def test_cross_branch_duplicates_with_different_atom_ids_share_one_label(self):
        left = fixture()
        right = left[[1, 0]]
        right.set_array("atom_id", np.array([17, 19]))
        rows = [{"id": key, "network": key, "recipe": "silicon", "branch": key,
                 "window": 0, "converged": True} for key in ("left", "right")]
        result = periodic.select(rows, {"left": left, "right": right}, [], 2)
        self.assertEqual([row["id"] for row in result["frames"]], ["left"])
        self.assertEqual(result["reused"], {"right": "left"})

    def test_variable_cells_remain_individual_observations(self):
        rows = [{"id": key, "network": "path", "recipe": "silicon", "branch": "path",
                 "window": window, "converged": True} for window, key in enumerate("abc")]
        structures = {"a": fixture(), "b": fixture(1.03), "c": fixture(.97)}
        self.assertEqual(periodic.segments(rows, structures), [])
        pick = periodic.select(rows, structures, [], 3)
        self.assertEqual(len(pick["frames"]), 3)
        self.assertEqual(pick["pairs"], [])
        label = dict(reference(structures["a"]), stress=[.02, 0, 0, 0, 0, .006],
                     stress_unit="eV/angstrom^3")
        point = diagnostics.evaluate(rows[:1], {"a": (structures["a"], label)}, [],
                                     lambda atoms: (label["energy"], label["forces"], np.zeros(6)),
                                     {"force_eV_A": .001, "pair_eV": .001, "stress_eV_A3": .004},
                                     force_observables=periodic.force_observables, require_pairs=False)
        self.assertAlmostEqual(point["points"][0]["stress_mae"], .026 / 6)
        self.assertEqual(point["failures"], [{"id": "a", "metric": "stress"}])
        self.assertFalse(point["passed"])

    def test_required_stress_rejects_missing_infinite_or_wrong_units(self):
        atoms = fixture()
        label = reference(atoms)
        self.assertEqual(checked_label(label, atoms), label)
        for updates in ({}, {"stress": [0.] * 6, "stress_unit": "GPa"},
                        {"stress": [0.] * 5 + [float("inf")], "stress_unit": "eV/angstrom^3"}):
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, "stress"):
                checked_label(dict(label, **updates), atoms, require_stress=True)

    def test_branch_lineage_retires_only_stopped_paths(self):
        first = {"id": "volume-low", "seed": "lower.extxyz", "velocity_seed": 42}
        second = {"id": "volume-high", "seed": "higher.extxyz", "velocity_seed": 76}
        original = SimpleNamespace(inventory={"branches": [first, second]})
        previous = SimpleNamespace(inventory={"branches": [first, second]},
                                   config={"sampling": {"adaptive": True}})
        end = {"step": 5, "positions_A": [[0., 0., 0.]], "cell_A": [[1., 0., 0.]], "rng_state": {"state": 2}}
        sample = {"trajectories": {first["id"]: {"end": end}, second["id"]: {"end": end}}}
        decision = {"exploration": {"branches": {first["id"]: {"passed": False},
                                                  second["id"]: {"passed": True}}}}
        updated = iteration._next_branches(original, previous, 2, sample, decision)
        self.assertEqual(updated, [dict(second, id="volume-high-r002", iteration_series=second["id"],
                                        md_restart=end)])


if __name__ == "__main__":
    unittest.main()
