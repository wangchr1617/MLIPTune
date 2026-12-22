from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from ase.build import bulk

from matris_workflow import cp2k
from matris_workflow.example import cp2k_replay
from matris_workflow.manifest import digest


class CP2KReferenceProtocolTests(unittest.TestCase):
    def setUp(self):
        self.atoms = bulk("Si", "diamond", a=5.43)
        self.atoms.new_array("atom_id", np.array([1, 2]))
        self.legacy = cp2k.reference_protocol({"cutoff": 300, "rel_cutoff": 40}, periodic="XYZ")
        self.spec = cp2k.reference_protocol({
            "cutoff": 300, "rel_cutoff": 40, "kpoints": [4, 4, 4], "gamma_centered": True,
        }, periodic="XYZ")
        scaffold = cp2k_replay(self.atoms, self.legacy).split("\n", 1)[1]
        self.log = (
            " DFT| Spin restricted Kohn-Sham (RKS) calculation        RKS\n"
            " DFT| Multiplicity           1\n"
            " DFT| Charge                 0\n"
            " QS| Density cutoff [a.u.]:      150.0\n"
            " QS| Relative density cutoff [a.u.]:      20.0\n"
            " BRILLOUIN| K-point scheme      Monkhorst-Pack\n"
            " BRILLOUIN| K-Point grid         4    4    4\n"
            " BRILLOUIN| Gamma-centered k-point mesh ON\n"
            " BRILLOUIN| K-Point point group symmetrization OFF\n"
            + scaffold.replace("1 Broyden 0.08", "1 Kerker/Diag.0.08")
        )

    def test_public_protocol_reproduces_input_and_log(self):
        from mlip_tune.integration import cp2k_deck, cp2k_reference_protocol, parse_cp2k_output
        settings = dict(cutoff=300, rel_cutoff=40, kpoints=[4, 4, 4], gamma_centered=True)
        protocol = cp2k_reference_protocol(settings, periodic="XYZ")
        self.assertEqual(cp2k_deck(self.atoms, protocol, valence={"Si": 4}),
                         cp2k.deck(self.atoms, self.spec, valence={"Si": 4}))
        self.assertEqual(parse_cp2k_output(self.log, self.atoms, protocol, include_protocol=True),
                         cp2k.parse_output(self.log, self.atoms, self.spec, include_protocol=True))

    def test_charge_and_spin_are_frozen_and_rendered(self):
        spec = cp2k.reference_protocol({"charge": 1, "multiplicity": 2}, periodic="XYZ")
        self.assertEqual({k: spec[k] for k in ("charge", "multiplicity", "uks")},
                         {"charge": 1, "multiplicity": 2, "uks": True})
        deck = cp2k.deck(self.atoms, spec, valence={"Si": 4})
        self.assertIn("    CHARGE 1\n    MULTIPLICITY 2\n    UKS T\n", deck)
        self.assertNotIn("UKS", cp2k.deck(self.atoms, self.legacy, valence={"Si": 4}))
        for options, message in (
            ({"charge": True}, "charge"),
            ({"charge": 1.5}, "charge"),
            ({"multiplicity": 0}, "multiplicity"),
            ({"multiplicity": 2, "uks": False}, "UKS"),
            ({"uks": 1}, "uks"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                cp2k.reference_protocol(options, periodic="XYZ")
        for options in ({"charge": 1}, {"multiplicity": 4}, {"multiplicity": 11}):
            spec = cp2k.reference_protocol(options, periodic="XYZ")
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "electron count"):
                cp2k.deck(self.atoms, spec, valence={"Si": 4})

    def test_log_charge_and_spin_are_checked_independently(self):
        spec = {**self.spec, "charge": 1, "multiplicity": 2, "uks": True}
        charged = (self.log.replace("Spin restricted Kohn-Sham (RKS) calculation        RKS",
                                    "Spin unrestricted (spin-polarized) Kohn-Sham calculation     UKS")
                   .replace("Multiplicity           1", "Multiplicity           2")
                   .replace("Charge                 0", "Charge                 1"))
        observed = cp2k.parse_output(charged, self.atoms, spec, include_protocol=True)[
            "observed_reference_protocol"]
        self.assertEqual({k: observed[k] for k in ("charge", "multiplicity", "uks")},
                         {"charge": 1, "multiplicity": 2, "uks": True})
        for old, new, diagnostic in (
            ("Charge                 1", "Charge                 0", "charge"),
            ("Multiplicity           2", "Multiplicity           1", "multiplicity"),
            ("     UKS", "     RKS", "spin"),
            (" DFT| Charge                 1\n", "", "charge"),
        ):
            with self.subTest(diagnostic=diagnostic), self.assertRaisesRegex(ValueError, diagnostic):
                cp2k.parse_output(charged.replace(old, new), self.atoms, spec)
        with self.assertRaisesRegex(ValueError, "charge"):
            cp2k.parse_output(charged, self.atoms, self.spec)
        gamma_only = {k: v for k, v in spec.items() if k not in ("kpoints", "gamma_centered")}
        with self.assertRaisesRegex(ValueError, "Synthetic"):
            cp2k.parse_output(cp2k_replay(self.atoms, gamma_only), self.atoms, gamma_only)

    def test_deck_records_explicit_grid_but_legacy_gamma_deck_is_retained(self):
        rendered = cp2k.deck(self.atoms, self.spec, valence={"Si": 4})
        self.assertEqual(self.spec["kpoints"], [4, 4, 4])
        self.assertIn("SCHEME MONKHORST-PACK 4 4 4", rendered)
        self.assertIn("GAMMA_CENTERED T", rendered)
        self.assertNotIn("&KPOINTS", cp2k.deck(self.atoms, self.legacy, valence={"Si": 4}))
        with self.assertRaisesRegex(ValueError, "nonperiodic"):
            cp2k.reference_protocol({"kpoints": [4, 4, 2]}, periodic="XY")
        with self.assertRaisesRegex(ValueError, "positive integers"):
            cp2k.reference_protocol({"kpoints": [0, 1, 1]}, periodic="XYZ")

    def test_log_protocol_mismatch_is_rejected(self):
        for changed, diagnostic in (
            (self.log.replace("4    4    4", "4    4    2"), "grid"),
            (self.log.replace("Gamma-centered k-point mesh ON", "different"), "centering"),
            (self.log.replace("150.0", "300.0"), "cutoff"),
            (self.log.replace("20.0", "40.0"), "cutoff"),
        ):
            with self.subTest(diagnostic=diagnostic), self.assertRaisesRegex(ValueError, diagnostic):
                cp2k.parse_output(changed, self.atoms, self.spec)
        with self.assertRaisesRegex(ValueError, "Gamma-only"):
            cp2k.parse_output(self.log, self.atoms, self.legacy)
        no_mesh = "\n".join(line for line in self.log.splitlines() if "BRILLOUIN|" not in line)
        with self.assertRaisesRegex(ValueError, "k-point"):
            cp2k.parse_output(no_mesh, self.atoms, self.spec)
        self.assertEqual(cp2k.parse_output(no_mesh, self.atoms, self.legacy)["scf_steps"], 1)

    def test_read_case_binds_reported_settings_to_input_and_output_hashes(self):
        with TemporaryDirectory() as tmp:
            result = Path(tmp)
            (result / "exit-code").write_text("0\n")
            (result / "input-hashes").write_text(f"{'f' * 64}  input.inp\n")
            (result / "output.log").write_text(self.log)
            frozen = {"protocol": self.spec, "asset_hashes": {}, "mode": "real"}
            label = cp2k.read_case(result, {"input_sha256": "f" * 64}, frozen, self.atoms)
            self.assertEqual(label["input_sha256"], "f" * 64)
            self.assertEqual(label["output_sha256"], digest(result / "output.log"))
            self.assertEqual(label["observed_reference_protocol"]["kpoints"], [4, 4, 4])
            self.assertEqual(label["observed_reference_protocol"]["cutoff"], 300)
