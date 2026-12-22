"""Protocol-only checks. No backend or scientific job is run."""
import unittest
from unittest.mock import Mock, patch

import mlip_tune as mt
from mlip_tune import integration


class IntegrationTests(unittest.TestCase):
    def test_operators(self):
        for name in integration.__all__:
            self.assertTrue(callable(getattr(integration, name)))
        self.assertEqual(integration.vasp_reference_protocol({"valence": {"Si": 4}})["functional"], "PBE")
        self.assertEqual(integration.cp2k_reference_protocol({}, periodic="XYZ")["periodic"], "XYZ")
        with self.assertRaises(ValueError):
            integration.vasp_reference_protocol({"periodic": "XY"})

    def test_diagnostics_selects_only_development(self):
        run = Mock(inventory={"development": ["dev"]}, config={"model": {"head": "default"}})
        with patch.object(integration, "_predictor") as predictor:
            frames, predict = integration.development_predictions(run, {"epoch": 1})
        run._labeled.assert_called_once_with(["dev"])
        run._verified_candidate.assert_called_once_with({"epoch": 1})
        self.assertIs(predict, predictor.return_value)
        self.assertIs(frames, run._labeled.return_value)

    def test_collision_matches_do_not_imply_tde_scope(self):
        cell = [[10, 0, 0], [0, 10, 0], [0, 0, 10]]
        protocol = dict(composition={"Si": 2}, collision_energies_eV=[1, 5], dt_fs=[.125, .1],
                        md=dict(ensemble="nve", duration_fs=1., temperature_K=300, temperature_tolerance_K=20.,
                                timestep_fs=.5, cell_A=cell))
        inputs = dict(composition={"Si": 2}, time_step_fs=.125, steps=8, temperature_K=[280, 310],
                      energies_eV=[0, 1, 5], cell_A=cell)
        self.assertTrue(mt.irradiation_scope(protocol, **inputs)["tde_coverage"])
        for ensemble in ("nvt", "npt", None):
            settings = dict(protocol["md"])
            if ensemble is None:
                settings.pop("ensemble")
            else:
                settings["ensemble"] = ensemble
            result = mt.irradiation_scope(protocol | {"md": settings}, **inputs)
            self.assertTrue(result["coverage"])
            self.assertFalse(result["tde_coverage"])
            self.assertEqual(result["gaps"], ["ensemble"])
        for change in (dict(temperature_K=[290, 321]), dict(temperature_K=[]), dict(cell_A=None),
                       dict(composition={"Si": 3}), dict(steps=9), dict(temperature_K=None)):
            result = mt.irradiation_scope(protocol, **(inputs | change))
            self.assertTrue(result["coverage"])
            self.assertFalse(result["tde_coverage"])
            self.assertTrue(result["gaps"])
        for change in (dict(energies_eV=[0]), dict(energies_eV=[2]), dict(time_step_fs=.15)):
            result = mt.irradiation_scope(protocol, **(inputs | change))
            self.assertFalse(result["coverage"])
            self.assertFalse(result["tde_coverage"])
        for change in (dict(energies_eV=[True]), dict(steps=False), dict(temperature_K=float("nan"))):
            with self.assertRaises(ValueError):
                mt.irradiation_scope(protocol, **(inputs | change))
