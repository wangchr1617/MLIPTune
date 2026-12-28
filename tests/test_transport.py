"""All lengths in Å, times in fs and diffusion coefficients in m²/s."""
import unittest

import numpy as np


def walk(seed=43, steps=4801, ions=32, coefficient=1.2e-8):
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(2 * (coefficient / 1.e-5) * 10)
    steps_A = rng.normal(scale=sigma, size=(steps, ions, 3))
    xyz = np.concatenate((steps_A.cumsum(0), np.zeros((steps, 4, 3))), axis=1)
    return np.arange(steps) * 10., xyz, list(range(ions))


class Diffusion(unittest.TestCase):
    def test_known_diffusion_has_consistent_units_windows_and_uncertainty(self):
        from mlip_tune.integration import analyze_transport
        t, xyz, ions = walk()
        out = analyze_transport(t, xyz, ions, reference_indices=list(range(len(ions), len(ions)+4)),
                                equilibrated=True, ballistic_fs=200.)
        self.assertEqual(out["status"], "converged", out["diagnostics"])
        self.assertLess(abs(out["D_m2_s"] / 1.2e-8 - 1.), .15)
        self.assertGreater(out["uncertainty_m2_s"], 0)
        self.assertGreaterEqual(len(out["diagnostics"]["window_D_m2_s"]), 3)
        self.assertGreaterEqual(out["diagnostics"]["fit_start_fs"], 200)
        self.assertGreaterEqual(out["diagnostics"]["effective_samples"], 8)
        np.testing.assert_allclose(out["msd_A2"][1], (np.diff(xyz[:, ions], axis=0)**2).sum(2).mean(),
                                   rtol=1.e-6)

    def test_equilibration_drift_ballistic_immobile_and_short_data(self):
        from mlip_tune.integration import analyze_transport
        t, xyz, ions = walk(37, steps=601, ions=8)
        linear = np.zeros_like(xyz)
        linear[:, ions] = t[:, None, None] * .02
        rigid = t[:, None, None] * np.ones_like(xyz) * .05
        for name, positions in (("rigid", rigid), ("ballistic", linear), ("immobile", xyz * 0),
                                ("tiny", xyz * 1.e-8), ("drift", rigid + xyz), ("short", xyz[:25])):
            with self.subTest(case=name):
                result = analyze_transport(t[:len(positions)], positions, ions, equilibrated=True)
                self.assertEqual(result["status"], "insufficient_sampling")
                self.assertNotIn("D_m2_s", result)
                self.assertGreater(len(result["msd_A2"]), 1)
        limited = analyze_transport(t, xyz, ions, equilibrated=False)
        self.assertEqual(limited["status"], "insufficient_sampling")
        self.assertNotIn("D_m2_s", limited)
        self.assertIn("equilibration_unconfirmed", limited["diagnostics"]["reasons"])

    def test_multi_seed_agreement_and_outlier_downgrade(self):
        from matris_workflow.transport import analyze_transport, pool_diffusion
        records = []
        for i, coefficient in enumerate((1.2e-8, 1.2e-8, 8.e-8)):
            t, xyz, ions = walk(43+i, coefficient=coefficient)
            records.append(analyze_transport(t, xyz, ions, reference_indices=[32, 33, 34, 35], equilibrated=True))
        self.assertEqual(pool_diffusion(records[:2])["status"], "converged")
        self.assertNotEqual(pool_diffusion(records)["status"], "converged")
        self.assertNotIn("D_m2_s", pool_diffusion([records[0], {"status": "insufficient_sampling"}]))

    def test_variable_cell_requires_validated_incremental_unwrapping(self):
        from matris_workflow.transport import analyze_transport, unwrap_periodic
        t, xyz, ions = walk(88, steps=400, ions=8)
        cells = np.array([np.eye(3) * (10 + .35*np.sin(i*.1)) for i in range(len(t))])
        cells_fixed = np.broadcast_to(np.eye(3) * 10, cells.shape)
        wrapped = xyz % 10
        np.testing.assert_allclose(unwrap_periodic(wrapped, cells_fixed) - wrapped[:1], xyz - xyz[:1],
                                   atol=1.e-11)
        raw = xyz + 50 * cells[:, 0, None, :]
        with self.assertRaisesRegex(ValueError, "variable"):
            analyze_transport(t, raw, ions, cells_A=cells)
        wrapped[1, 0] = wrapped[0, 0] + [4.99, 0, 0]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            unwrap_periodic(wrapped, cells_fixed)
        # Image counters times a breathing box would spuriously amplify the motion.
        still = np.zeros_like(xyz)
        still[:, 0, 0] = 1.5
        unwrapped = unwrap_periodic(still, cells)
        np.testing.assert_allclose(unwrapped, still, atol=1.e-12)

    def test_nonuniform_time_or_wrong_identity_fails_closed(self):
        from matris_workflow.transport import analyze_transport
        t, xyz, ions = walk(35, steps=110, ions=7)
        for bad_t, bad_i in ((t[::-1], ions), (t*t, ions), (t, [2, 2]), (t, [-1])):
            with self.assertRaises(ValueError):
                analyze_transport(bad_t, xyz, bad_i)
