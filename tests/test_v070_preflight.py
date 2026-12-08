"""Exercise read-only project preflight with generated offline fixtures."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from matris_workflow.example import make_example


class TestProjectPreflight(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.config = make_example(Path(temporary.name) / "project", recipe="periodic")
        self.root = self.config.parent

    def check(self):
        from matris_workflow.preflight import check_config

        return check_config(self.config)

    def issues(self):
        report = self.check()
        expected = self.config if "\0" in str(self.config) else self.config.resolve()
        self.assertEqual(report["config"], str(expected))
        self.assertFalse(report["passed"])
        return {issue["field"]: issue for issue in report["issues"]}

    def change_config(self, edit):
        self.config.write_text(edit(self.config.read_text()))

    def change_inventory(self, edit):
        path = self.root / "inventory.json"
        inventory = json.loads(path.read_text())
        edit(inventory)
        path.write_text(json.dumps(inventory))

    def make_real(self, reference):
        starting = self.root / "starting.pth.tar"
        starting.write_bytes(b"synthetic starting weights")
        self.change_config(lambda text: text.replace('mode = "replay"', 'mode = "real"')
                           .split("[model]")[0]
                           + f'[model]\nbackend = "matris"\ndevice = "cpu"\nweights = "{starting.name}"\n'
                           + f'sha256 = "{hashlib.sha256(starting.read_bytes()).hexdigest()}"\n'
                           + reference + '\n[gates]\npair_eV = 0.05\nforce_eV_A = 0.08\n')
        self.change_inventory(lambda data: [row.update(label_sha256="a" * 64)
                                            for row in data["evaluation"]])
        return starting

    def test_both_replay_recipes_pass_without_modifying_bundle(self):
        original = {path.name: path.read_bytes() for path in self.root.iterdir()}
        report = self.check()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["issues"], [])
        self.assertEqual(original, {path.name: path.read_bytes() for path in self.root.iterdir()})
        self.config = make_example(self.root.parent / "chloride", recipe="w12_chloride")
        report = self.check()
        self.assertTrue(report["passed"], report)

    def test_reports_parse_error_and_missing_config(self):
        self.config.write_text("mode = [")
        self.assertIn("TOML", self.issues()["config"]["message"])
        self.config.unlink()
        self.assertIn("read", self.issues()["config"]["message"].lower())

    def test_reports_unknown_keys_missing_fields_and_files_together(self):
        self.change_config(lambda text: text.replace("label_budget", "lable_budget")
                           .replace("coefficient", "coeficient")
                           .replace("inventory.json", "missing.json").split("[gates]")[0])
        issues = self.issues()
        self.assertEqual(issues["lable_budget"]["suggestion"], "label_budget")
        self.assertEqual(issues["model.coeficient"]["suggestion"], "model.coefficient")
        self.assertIn("label_budget", issues)
        self.assertTrue({"gates", "gates.pair_eV", "gates.force_eV_A"} <= issues.keys())
        self.assertIn("missing.json", issues["inventory"]["message"])

    def test_reference_protocol_reports_separate_invalid_fields(self):
        self.change_config(lambda text: text.replace("[cp2k.elements.Si]",
                           '[cp2k]\ncutoff = -5\neps_scf = inf\nmultiplicity = 3\nuks = false\n'
                           + 'kpoints = [2, 0, 3]\n[cp2k.elements.Si]'))
        self.assertTrue({"cp2k.cutoff", "cp2k.eps_scf", "cp2k.uks", "cp2k.kpoints"} <= self.issues().keys())

    def test_overlapping_development_and_evaluation_report_both_paths(self):
        evaluation = self.root / "evaluation-1.extxyz"
        evaluation.write_bytes((self.root / "development-0.extxyz").read_bytes())
        self.assertTrue(any("development-0.extxyz" in issue["message"] and evaluation.name in issue["message"]
                            for issue in self.issues().values()))

    def test_sealed_label_availability_is_deferred_and_alias_cannot_be_hashed(self):
        path = self.root / "coincidentally-local.json"
        sealed_digest = "a" * 64
        self.change_inventory(lambda data: (
            data.update(sealed_evaluation=True),
            data["evaluation"][0].update(label="site-only.json", label_sha256=sealed_digest),
            data["evaluation"][1].update(label=path.name, label_sha256=sealed_digest),
        ))
        # A deliberately broken link provides a path alias without creating a label.
        path.symlink_to(self.root / "absent.json")
        self.assertTrue(self.check()["passed"])
        self.change_inventory(lambda data: data["development"][0].update(label="absent.json"))
        message = self.issues()["inventory.development[0].label"]["message"]
        self.assertIn("independent label", message.lower())

    def test_weight_committee_assets_and_element_coverage_are_checked_together(self):
        starting = self.make_real(
            '[cp2k]\nasset_dir = "cp2k"\n[cp2k.sha256]\n'
            + f'BASIS_MOLOPT = "{"a" * 64}"\nGTH_POTENTIALS = "{"b" * 64}"\n'
            + f'"dftd3.dat" = "{"c" * 64}"\n')
        starting.write_bytes(b"changed bytes")
        (self.root / "cp2k").mkdir()
        for name in ("BASIS_MOLOPT", "GTH_POTENTIALS", "dftd3.dat"):
            (self.root / "cp2k" / name).write_bytes(b"synthetic CP2K asset")
        (self.root / "committee.pth.tar").write_bytes(b"changed committee member")
        self.change_config(lambda text: text + '\n[selection]\nstrategy = "committee"\ntop_k = 2\n'
                           + f'[[selection.members]]\nweights = "committee.pth.tar"\nsha256 = "{"d" * 64}"\n'
                           + f'[[selection.members]]\nweights = "missing.pth.tar"\nsha256 = "{"e" * 64}"\n')
        self.assertTrue({"model.sha256", "cp2k.sha256.BASIS_MOLOPT", "cp2k.sha256.GTH_POTENTIALS",
                         "cp2k.sha256.dftd3.dat", "cp2k.elements.Si.valence",
                         "selection.members[0].sha256", "selection.members[1].weights"} <= self.issues().keys())

    def test_external_vasp_potcar_digest_and_charged_valence(self):
        with TemporaryDirectory() as directory:
            potential = Path(directory) / "POTCAR"
            potential.write_bytes(b"test PAW data")
            self.make_real(f'[vasp]\npotcar = "{potential}"\n'
                           + f'potcar_sha256 = "{hashlib.sha256(potential.read_bytes()).hexdigest()}"\n')
            self.change_config(lambda text: 'oracle = "vasp"\n' + text)
            self.assertTrue(self.check()["passed"])
            potential.write_bytes(b"changed PAW data")
            self.change_config(lambda text: text.replace("[vasp]", "[vasp]\ncharge = 1"))
            self.assertTrue({"vasp.potcar_sha256", "vasp.valence.Si"} <= self.issues().keys())

    def test_inventory_labels_outside_real_bundle_are_supported(self):
        potential = self.root / "POTCAR"
        potential.write_bytes(b"test PAW data")
        self.make_real(f'[vasp]\npotcar = "{potential}"\n'
                       + f'potcar_sha256 = "{hashlib.sha256(potential.read_bytes()).hexdigest()}"\n')
        self.change_config(lambda text: 'oracle = "vasp"\n' + text)
        self.change_inventory(lambda data: data["evaluation"][0].update(label="external/eval.json"))
        report = self.check()
        self.assertTrue(report["passed"], report)

    def test_potcar_element_assets_keep_checking_after_bad_configuration(self):
        potential = self.root / "Si.POTCAR"
        potential.write_bytes(b"silicon PAW data")
        self.make_real('[vasp]\nkpoints = [1, 1, 1]\nkspacing = 0.2\n'
                       '[vasp.potcars.Si]\npath = "Si.POTCAR"\n'
                       f'sha256 = "{hashlib.sha256(potential.read_bytes()).hexdigest()}"\n'
                       '[vasp.potcars.Ge]\npath = "Ge.POTCAR"\nsha256 = "placeholder"\n')
        self.change_config(lambda text: 'oracle = "vasp"\n' + text)
        self.assertTrue({"vasp.kpoints", "vasp.potcars.Ge.path", "vasp.potcars.Ge.sha256"} <= self.issues().keys())

    def test_malformed_inventory_and_contains_nul_config_path(self):
        inventory = self.root / "inventory.json"
        inventory.write_text('{"branches": [null, {"windows": 3}], "development": {}, "evaluation": [false]}')
        self.assertTrue({"inventory.branches[0]", "inventory.branches[1].windows", "inventory.development",
                         "inventory.evaluation[0]"} <= self.issues().keys())
        self.config = Path(str(self.config) + "\0")
        self.assertIn("Cannot read", self.issues()["config"]["message"])

    def test_path_to_existing_independent_label_is_never_hashed_via_hardlink(self):
        self.make_real('[cp2k]\nasset_dir = "cp2k"\n[cp2k.elements.Si]\nvalence = 4\n')
        weight = self.root / "starting.pth.tar"
        weight.unlink()
        weight.hardlink_to(self.root / "evaluation-0.json")
        self.change_inventory(lambda data: data.update(sealed_evaluation=True))
        issue = self.issues()["model.weights"]
        self.assertIn("independent label", issue["message"].lower())

    def test_selection_reports_invalid_policy_even_with_unavailable_member(self):
        self.make_real('[cp2k]\nasset_dir = "cp2k"\n[cp2k.elements.Si]\nvalence = 4\n')
        self.change_config(lambda text: text + '\n[selection]\nstrategy = "committee"\ntop_k = -1\ntop_fraction = 4\n'
                           + f'[[selection.members]]\nweights = "missing.pth.tar"\nsha256 = "{"d" * 64}"\n')
        self.assertTrue({"selection.top_k", "selection.top_fraction", "selection.members[0].weights"}
                        <= self.issues().keys())
