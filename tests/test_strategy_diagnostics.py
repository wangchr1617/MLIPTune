import unittest

import numpy as np


class StrategyDiagnosticsTests(unittest.TestCase):
    def test_overlap_matching_preserves_unstable_frequency_sign(self):
        from ase import units
        from matris_workflow.strategy_diagnostics import match_frequencies

        axes = np.eye(3)
        reference = np.array([1., 4., 9.]), axes
        candidate = np.array([4., -9., 1.]), axes[:, [2, 0, 1]]
        frequencies, overlap = match_frequencies(reference, candidate)
        factor = units._hbar * 1e10 / np.sqrt(units._e * units._amu) / units.invcm
        np.testing.assert_allclose(frequencies / factor, [-3., 1., 2.])
        np.testing.assert_allclose(overlap, [1., 1., 1.])

    def test_development_diagnostic_keeps_missing_energy_pairs_unscored(self):
        from matris_workflow.strategy_diagnostics import error_metrics

        record = {"points": [{"force_mae": .2}, {"force_mae": .4}], "pairs": []}
        error = error_metrics(record)
        self.assertAlmostEqual(error["force_mae_eV_A"], .3)
        self.assertIsNone(error["pair_mae_eV"])
        record["pairs"] = [{"error": -.02}, {"error": .04}]
        self.assertAlmostEqual(error_metrics(record)["pair_mae_eV"], .03)
