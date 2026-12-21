"""Missing head metadata is a narrow compatibility case for legacy local EF models."""
from types import SimpleNamespace as NS
import unittest

import mlip_tune as mt
from matris_workflow.backends import mace


def old_model():
    output = NS(irreps_out=NS(dim=1))
    return NS(atomic_numbers=[1, 14], atomic_energies_fn=NS(atomic_energies=NS(shape=(1, 2))),
              readouts=[NS(linear=output), NS(linear_2=output, num_heads=1)])


class LegacyMaceTests(unittest.TestCase):
    def test_known_single_head_only_with_legacy_default_requested(self):
        model = old_model()
        self.assertEqual(mace.select_head(model, "Default", legacy_ef=True), "Default")
        self.assertFalse(hasattr(model, "heads"))
        model.atomic_energies_fn.atomic_energies.shape = (2,)
        self.assertEqual(mace.select_head(model, "Default", legacy_ef=True), "Default")
        for name in (None, "default", "target"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "head"):
                mace.select_head(model, name, legacy_ef=True)
        with self.assertRaisesRegex(ValueError, "head"):
            mace.select_head(model, "Default")
        with mt.TrustPolicy().activate(), self.assertRaisesRegex(ValueError, "head"):
            mace.select_head(model, "Default", legacy_ef=True)

    def test_missing_head_does_not_hide_ambiguous_or_malformed_layout(self):
        for change in (lambda m: setattr(m, "heads", None), lambda m: setattr(m, "heads", []),
                       lambda m: setattr(m, "readouts", []),
                       lambda m: setattr(m, "readouts", [NS()]),
                       lambda m: setattr(m, "num_heads", 2),
                       lambda m: setattr(m, "scale_shift", NS(scale=NS(shape=(2,)), shift=NS(shape=(1,)))),
                       lambda m: setattr(m.readouts[-1], "num_heads", 2),
                       lambda m: setattr(m.readouts[0].linear.irreps_out, "dim", 2),
                       lambda m: setattr(m.atomic_energies_fn.atomic_energies, "shape", (2, 2))):
            model = old_model()
            change(model)
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "head"):
                mace.select_head(model, "Default", legacy_ef=True)

    def test_explicit_heads_keep_case_and_must_match_even_in_legacy_mode(self):
        model = old_model()
        model.heads = ["default"]
        self.assertEqual(mace.select_head(model, None, legacy_ef=True), "default")
        with self.assertRaisesRegex(ValueError, "head"):
            mace.select_head(model, "Default", legacy_ef=True)
