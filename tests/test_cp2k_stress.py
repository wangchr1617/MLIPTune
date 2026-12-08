import unittest

import numpy as np
from ase.build import bulk
from ase.units import GPa

from matris_workflow import cp2k
from matris_workflow.example import cp2k_replay


STRESS_HEADER = " STRESS| Analytical stress tensor [GPa]"
STRESS_BLOCK = """
 STRESS| Analytical stress tensor [GPa]
 STRESS|                               x                   y                   z
 STRESS| x          1.00000000000E+00   6.00000000000E+00   5.00000000000E+00
 STRESS| y          6.00000000000E+00   2.00000000000E+00   4.00000000000E+00
 STRESS| z          5.00000000000E+00   4.00000000000E+00   3.00000000000E+00
 STRESS| 1/3 Trace 2.00000000000E+00
 STRESS| Eigenvectors and eigenvalues of the analytical stress tensor [GPa]
 STRESS| x          0.00000000000E+00   0.00000000000E+00   0.00000000000E+00
"""


class CP2KStressTests(unittest.TestCase):
    def setUp(self):
        self.atoms = bulk("Si", "diamond", a=5.43)
        self.atoms.new_array("atom_id", np.array([1, 2]))
        self.options = {"cutoff": 600, "rel_cutoff": 60}
        self.legacy = cp2k.reference_protocol(self.options, periodic="XYZ")
        scaffold = cp2k_replay(self.atoms, self.legacy).split("\n", 1)[1]
        self.log = (
            " DFT| Spin restricted Kohn-Sham (RKS) calculation        RKS\n"
            " DFT| Multiplicity           1\n"
            " DFT| Charge                 0\n"
            " QS| Density cutoff [a.u.]:      300.0\n"
            " QS| Relative density cutoff [a.u.]:      30.0\n"
            + scaffold
        )

    def test_opt_in_keeps_old_protocol_and_deck(self):
        disabled = cp2k.reference_protocol(dict(self.options, stress=False), periodic="XYZ")
        self.assertEqual(disabled, self.legacy)
        old_deck = cp2k.deck(self.atoms, disabled, valence={"Si": 4})
        self.assertNotIn("STRESS_TENSOR", old_deck)
        self.assertNotIn("stress", cp2k.parse_output(self.log, self.atoms, disabled))
        spec = cp2k.reference_protocol(dict(self.options, stress=True), periodic="XYZ")
        self.assertIs(spec["stress"], True)
        self.assertEqual(spec["stress_order"], ["xx", "yy", "zz", "yz", "xz", "xy"])
        self.assertEqual(spec["stress_unit"], "eV/angstrom^3")
        self.assertEqual(spec["stress_sign"], "cauchy_tension_positive")
        self.assertEqual(spec["stress_method"], "analytical")
        deck = cp2k.deck(self.atoms, spec, valence={"Si": 4})
        self.assertIn("  STRESS_TENSOR ANALYTICAL\n", deck)
        self.assertIn("    &STRESS_TENSOR ON\n", deck)
        for value, periodic in [(True, "XY"), ("yes", "XYZ")]:
            with self.assertRaisesRegex(ValueError, "[Ss]tress"):
                cp2k.reference_protocol(dict(self.options, stress=value), periodic=periodic)

    def test_reads_analytical_pressure_as_ase_stress(self):
        spec = cp2k.reference_protocol(dict(self.options, stress=True), periodic="XYZ")
        label = cp2k.parse_output(self.log + STRESS_BLOCK, self.atoms, spec, include_protocol=True)
        np.testing.assert_allclose(label["stress"], -GPa * np.arange(1, 7), rtol=1e-13)
        self.assertEqual(label["stress_unit"], spec["stress_unit"])
        self.assertEqual(label["stress_order"], spec["stress_order"])
        self.assertEqual(label["stress_sign"], spec["stress_sign"])
        self.assertEqual(label["stress_method"], spec["stress_method"])
        self.assertTrue(label["observed_reference_protocol"]["stress"])
        bar = cp2k.parse_output(self.log + STRESS_BLOCK.replace("GPa", "bar"), self.atoms, spec)
        np.testing.assert_allclose(bar["stress"], -GPa * 1e-4 * np.arange(1, 7), rtol=1e-13)

    def test_rejects_wrong_or_invalid_stress_tensors(self):
        spec = cp2k.reference_protocol(dict(self.options, stress=True), periodic="XYZ")
        for block in (
            "",
            STRESS_BLOCK.replace(STRESS_HEADER, STRESS_HEADER.replace("Analytical", "Numerical")),
            STRESS_BLOCK.replace(STRESS_HEADER, STRESS_HEADER.replace("GPa", "eV")),
            STRESS_BLOCK.replace("6.00000000000E+00", "NaN", 1),
            STRESS_BLOCK.replace("6.00000000000E+00", "Inf", 1),
            STRESS_BLOCK.replace("6.00000000000E+00", "7.00000000000E+00", 1),
            STRESS_BLOCK.replace(" STRESS| z", " STRESS| x", 1),
            STRESS_BLOCK.replace(" STRESS| 1/3 Trace", " STRESS| z 5 4 3\n STRESS| 1/3 Trace", 1),
            STRESS_BLOCK + STRESS_BLOCK,
        ):
            with self.subTest(block=block), self.assertRaisesRegex(ValueError, "[Ss]tress"):
                cp2k.parse_output(self.log + block, self.atoms, spec)
        with self.assertRaisesRegex(ValueError, "[Ss]tress"):
            cp2k.parse_output(self.log + STRESS_BLOCK, self.atoms, self.legacy)
        with self.assertRaisesRegex(ValueError, "[Ss]tress"):
            cp2k.parse_output(self.log + STRESS_BLOCK, self.atoms, dict(spec, stress_unit="bar"))
