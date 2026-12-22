import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as XML

import numpy as np
from ase import Atoms
from ase.units import GPa

from matris_workflow.manifest import digest, file_map, geometry, geometry_id, load, save, write_geometry
from matris_workflow.oracles import get_oracle, vasp
from matris_workflow.prepare import import_project
from matris_workflow.run import Run
from matris_workflow.hpc import write_script
from matris_workflow.recipes import periodic


def xml_fixture(atoms, *, energy=-12.5, strain_stress=None, charge=0, species_order=None):
    root = XML.Element("modeling")
    atominfo = XML.SubElement(root, "atominfo")
    atoms_arr = XML.SubElement(XML.SubElement(atominfo, "array", name="atoms"), "set")
    symbols = atoms.get_chemical_symbols()
    elements = sorted(set(symbols)) if species_order is None else species_order
    order = sorted(range(len(atoms)), key=lambda i: elements.index(symbols[i]))
    for index in order:
        symbol = symbols[index]
        row = XML.SubElement(atoms_arr, "rc")
        XML.SubElement(row, "c").text = symbol
        XML.SubElement(row, "c").text = str(elements.index(symbol) + 1)
    type_arr = XML.SubElement(XML.SubElement(atominfo, "array", name="atomtypes"), "set")
    for symbol in elements:
        row = XML.SubElement(type_arr, "rc")
        for field in (str(symbols.count(symbol)), symbol, "28.086", "4.0", f"PAW_PBE {symbol}"):
            XML.SubElement(row, "c").text = field
    parameters = XML.SubElement(XML.SubElement(root, "parameters"), "separator", name="fields")
    for key, value in {"ENCUT": "450", "EDIFF": "1E-06", "NELM": "120", "NSW": "0", "IBRION": "-1",
                       "ISIF": "2", "ISPIN": "1", "ISMEAR": "0", "SIGMA": "0.05", "NELECT": str(4 * len(atoms) - charge),
                       "ISYM": "0", "GGA": "PE"}.items():
        XML.SubElement(parameters, "i", name=key).text = value
    generation = XML.SubElement(XML.SubElement(root, "kpoints"), "generation", param="Gamma")
    XML.SubElement(generation, "v", name="divisions").text = "2 2 2"
    XML.SubElement(generation, "v", name="usershift").text = "0 0 0"

    def array(parent, name, rows):
        node = XML.SubElement(parent, "varray", name=name)
        for row in rows:
            XML.SubElement(node, "v").text = " ".join(map(str, row))

    def structure(parent, name=None):
        result = XML.SubElement(parent, "structure", **({"name": name} if name else {}))
        array(XML.SubElement(result, "crystal"), "basis", atoms.cell[:])
        array(result, "positions", atoms.get_scaled_positions(wrap=False)[order])

    structure(root, "initialpos")
    calculation = XML.SubElement(root, "calculation")
    for value in (energy + 0.3, energy + 1e-7, energy):
        step = XML.SubElement(XML.SubElement(calculation, "scstep"), "energy")
        XML.SubElement(step, "i", name="e_fr_energy").text = str(value)
    structure(calculation)
    array(calculation, "forces", [[0.05, 0.0, -0.02], [-0.05, 0.0, 0.02]])
    if strain_stress is None:
        strain_stress = [[-3, 4, -5], [4, -6, -2], [-5, -2, -9]]
    array(calculation, "stress", strain_stress)
    XML.SubElement(XML.SubElement(calculation, "energy"), "i", name="e_fr_energy").text = str(energy)
    structure(root, "finalpos")
    return root


class VaspOracleTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.external = self.root / "external-potentials" / "synthetic.dat"
        self.external.parent.mkdir()
        self.external.write_text("Synthetic test asset. Contains no VASP potential data.\n")
        self.settings = {"encut": 450, "kpoints": [2, 2, 2], "stress": True,
                         "potcar": str(self.external), "potcar_sha256": digest(self.external)}
        self.atoms = Atoms("Si2", positions=[[0, 0, 0], [1.35, 1.35, 1.35]], cell=np.eye(3)*5.4, pbc=True)
        self.atoms.set_array("atom_id", np.array([17, 6]))
        self.spec = vasp.reference_protocol(self.settings, periodic)

    def test_xml_rejects_non_pbe_corrections_in_effective_parameters_or_incar(self):
        for tag, active in (("IVDW", "12"), ("IVDW    ", "11"), ("LDAU", "T"),
                            ("LHFCALC", ".TRUE."), ("METAGGA", "SCAN"), ("LUSE_VDW", "True"),
                            ("LVDW", "T"), ("IVDW", "unknown"), ("LDAU", "maybe")):
            for origin in ("parameters", "incar"):
                doc = xml_fixture(self.atoms)
                parent = doc.find("parameters/separator") if origin == "parameters" else XML.SubElement(doc, "incar")
                XML.SubElement(parent, "i", name=tag).text = active
                with self.subTest(tag=tag, origin=origin), self.assertRaisesRegex(ValueError, "PBE"):
                    vasp.parse_output(XML.tostring(doc), self.atoms, self.spec)

    def test_xml_accepts_disabled_non_pbe_flags_and_rejects_ambiguous_duplicates(self):
        doc = xml_fixture(self.atoms)
        for group in (doc.find("parameters/separator"), XML.SubElement(doc, "incar")):
            for key, value in (("IVDW", "0"), ("LDAU", "F"), ("LHFCALC", ".FALSE."),
                               ("LVDW", "False"), ("METAGGA", "--"), ("LUSE_VDW", "F")):
                XML.SubElement(group, "i", name=key).text = value
        self.assertEqual(vasp.parse_output(XML.tostring(doc), self.atoms, self.spec)["energy"], -12.5)
        XML.SubElement(doc.find("parameters/separator"), "i", name="IVDW   ").text = "0"
        with self.assertRaisesRegex(ValueError, "PBE"):
            vasp.parse_output(XML.tostring(doc), self.atoms, self.spec)

    def test_public_vasp_reference_matches_ase_units(self):
        from mlip_tune.integration import parse_vasp_output, vasp_reference_protocol
        protocol = vasp_reference_protocol(self.settings | {"valence": {"Si": 4}})
        xml = XML.tostring(xml_fixture(self.atoms))
        obs = parse_vasp_output(xml, self.atoms, protocol, species_order=["Si"])
        self.assertEqual(obs["atom_ids"], [17, 6])
        np.testing.assert_allclose(obs["stress"], np.array([3, 6, 9, 2, 5, -4]) * 0.1 * GPa)

    def test_selection_and_ase_stress(self):
        self.assertIs(get_oracle({"oracle": "vasp", "vasp": self.settings}), vasp)
        obs = vasp.parse_output(XML.tostring(xml_fixture(self.atoms)), self.atoms, self.spec)
        self.assertEqual(obs["energy"], -12.5)
        self.assertEqual(obs["energy_quantity"], "electronic_free_energy")
        self.assertEqual(obs["atom_ids"], [17, 6])
        np.testing.assert_allclose(obs["stress"], np.array([3, 6, 9, 2, 5, -4]) * 0.1 * GPa)

    def test_verified_external_poscar_order_preserves_atom_ids_coordinates_forces_and_paw(self):
        atoms = self.atoms.copy()
        atoms.set_chemical_symbols(["Si", "Ge"])
        expected = ["Si", "Ge"]
        doc = xml_fixture(atoms, species_order=expected)
        payload = XML.tostring(doc)
        with self.assertRaisesRegex(ValueError, "order"):
            vasp.parse_output(payload, atoms, self.spec)
        for order in (expected, tuple(expected)):
            label = vasp.parse_output(payload, atoms, self.spec, species_order=order)
            self.assertEqual(label["atom_ids"], [17, 6])
            self.assertEqual(label["forces"], [[.05, 0., -.02], [-.05, 0., .02]])
            self.assertEqual(label["observed_reference_protocol"]["pseudopotentials"], ["PAW_PBE Si", "PAW_PBE Ge"])
        for invalid in ([], ["Si", "Si", "Ge"], ["Ge", "Si"], ["Si"], ["Si", "C"], "Si Ge", 1, {"Si", "Ge"}):
            with self.subTest(order=invalid), self.assertRaisesRegex(ValueError, "species order"):
                vasp.parse_output(payload, atoms, self.spec, species_order=invalid)
        for field, value in (("atominfo/array[@name='atomtypes']/set/rc/c[2]", "Ge"),
                             ("atominfo/array[@name='atomtypes']/set/rc/c[4]", "3"),
                             ("atominfo/array[@name='atoms']/set/rc/c[2]", "2"),
                             ("calculation/structure/varray[@name='positions']/v", ".2 .3 .4")):
            changed = XML.fromstring(payload)
            changed.find(field).text = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                vasp.parse_output(XML.tostring(changed), atoms, self.spec, species_order=expected)
        mixed = atoms + atoms
        with self.assertRaisesRegex(ValueError, "species order"):
            vasp.parse_output(payload, mixed, self.spec, species_order=expected)

    def test_xml_reads_vasp_effective_cutoff_alias_with_matching_deck_echo(self):
        doc = xml_fixture(self.atoms)
        doc.find(".//i[@name='ENCUT']").set("name", "ENMAX")
        echo = XML.SubElement(XML.SubElement(doc, "incar"), "i", name="ENCUT")
        echo.text = "450.000000"
        label = vasp.parse_output(XML.tostring(doc), self.atoms, self.spec)
        self.assertEqual(label["observed_reference_protocol"]["encut"], 450.0)
        echo.text = "425"
        with self.assertRaisesRegex(ValueError, "echo mismatch"):
            vasp.parse_output(XML.tostring(doc), self.atoms, self.spec)

    def test_xml_reads_vasp_660_space_padded_gga(self):
        for echo_name in (None, "GGA", "GGA    "):
            with self.subTest(echo=echo_name):
                doc = xml_fixture(self.atoms)
                effective = doc.find("parameters//i[@name='GGA']")
                effective.set("type", "string")
                effective.set("name", "GGA    ")
                if echo_name:
                    XML.SubElement(XML.SubElement(doc, "incar"), "i", name=echo_name).text = "PE"
                label = vasp.parse_output(XML.tostring(doc), self.atoms, self.spec)
                self.assertEqual(label["observed_reference_protocol"]["functional"], "PBE")

    def test_xml_requires_one_effective_gga_even_with_matching_echo(self):
        for entries in ([], [("GGA    ", "PS")], [("GGA", "")], [("gga", "PE")],
                        [(" GGA", "PE")], [("GGA\t", "PE")], [("GGA\u00a0", "PE")],
                        [("GGA", "PE"), ("GGA", "PE")], [("GGA", "PE"), ("GGA    ", "PE")],
                        [("GGA", "PE"), ("GGA    ", "PS")], [("GGA ", "PE"), ("GGA    ", "PE")]):
            with self.subTest(entries=entries):
                doc = xml_fixture(self.atoms)
                fields = doc.find("parameters/separator")
                fields.remove(fields.find("i[@name='GGA']"))
                for name, value in entries:
                    XML.SubElement(fields, "i", name=name).text = value
                XML.SubElement(XML.SubElement(doc, "incar"), "i", name="GGA").text = "PE"
                with self.assertRaisesRegex(ValueError, "GGA"):
                    vasp.parse_output(XML.tostring(doc), self.atoms, self.spec)

    def test_xml_rejects_conflicting_or_duplicate_gga_echo(self):
        for entries in ([("GGA", "PS")], [("GGA    ", "PS")], [("GGA", "")],
                        [("GGA", "PE"), ("GGA", "PE")], [("GGA", "PE"), ("GGA    ", "PE")],
                        [("GGA ", "PE"), ("GGA    ", "PS")]):
            with self.subTest(entries=entries):
                doc = xml_fixture(self.atoms)
                incar = XML.SubElement(doc, "incar")
                for name, value in entries:
                    XML.SubElement(incar, "i", name=name).text = value
                with self.assertRaisesRegex(ValueError, "echo mismatch: GGA"):
                    vasp.parse_output(XML.tostring(doc), self.atoms, self.spec)

    def test_change_in_energy_matches_hydrostatic_and_shear_tensor(self):
        voigt = vasp.parse_output(XML.tostring(xml_fixture(self.atoms)), self.atoms, self.spec)["stress"]
        volume = self.atoms.get_volume()
        dx = 0.0005
        def slope(direction, deformation):
            energies = []
            for sign in (-1, 1):
                perturbed = self.atoms.copy()
                perturbed.set_cell(self.atoms.cell[:].dot(np.eye(3) + sign * dx * deformation), scale_atoms=True)
                xml = xml_fixture(perturbed, energy=-12.5 + sign * dx * volume * direction)
                energies.append(vasp.parse_output(XML.tostring(xml), perturbed, self.spec)["energy"])
            return (energies[1] - energies[0]) / (2 * dx * volume)
        self.assertAlmostEqual(sum(voigt[:3]), slope(18 * .1 * GPa, np.eye(3)))
        yz = np.zeros((3, 3))
        yz[1, 2] = yz[2, 1] = 0.5
        xy = np.zeros((3, 3))
        xy[0, 1] = xy[1, 0] = 0.5
        self.assertAlmostEqual(voigt[3], slope(2 * .1 * GPa, yz))
        self.assertAlmostEqual(voigt[5], slope(-4 * .1 * GPa, xy))

    def test_xml_rejects_incomplete_unconverged_and_protocol_mismatches(self):
        for desc, query, replacement in (
            ("ENCUT", ".//i[@name='ENCUT']", "440"),
            ("ISPIN", ".//i[@name='ISPIN']", "2"),
            ("ISIF", ".//i[@name='ISIF']", "0"),
            ("k-point", ".//v[@name='divisions']", "2 3 2"),
            ("electron", ".//i[@name='NELECT']", "7"),
            ("SCF", "./calculation/scstep[2]/energy/i", "-11.8"),
            ("geometry", "./calculation/structure/varray/v", "0.1 0 0"),
            ("order", "./atominfo/array[@name='atoms']/set/rc/c", "Ge"),
            ("finite", "./calculation/varray[@name='forces']/v", "NaN 0 0"),
        ):
            with self.subTest(desc=desc):
                model = xml_fixture(self.atoms)
                model.find(query).text = replacement
                with self.assertRaises(ValueError):
                    vasp.parse_output(XML.tostring(model), self.atoms, self.spec)
        model = xml_fixture(self.atoms)
        with self.assertRaises(ValueError):
            vasp.parse_output(XML.tostring(model)[:-6], self.atoms, self.spec)
        model.remove(model.find("calculation"))
        with self.assertRaises(ValueError):
            vasp.parse_output(XML.tostring(model), self.atoms, self.spec)

    def test_portable_array_and_asset_integrity(self):
        pack = self.root / "label-pack"
        job_dir = pack / "cases" / "candidate"
        job_dir.mkdir(parents=True)
        vasp.initialize_assets(self.settings, self.root, self.root / "input-assets")
        hashes = vasp.prepare_pack(self.settings, None, pack, real=True)
        job = dict(vasp.write_case(job_dir, self.atoms, self.spec, self.settings), id="candidate",
                   geometry_id=geometry_id(self.atoms))
        (pack / "case-list.txt").write_text("candidate\n")
        report = {"jobs": [job], "protocol": self.spec, "asset_hashes": hashes, "mode": "real", "oracle": "vasp"}
        save(pack / "report.json", report)
        save(pack / "receipt.json", {"schema_version": 1, "files": file_map(pack)})
        Run._verify(pack)
        self.assertEqual(job["input_hashes"].keys(), {"INCAR", "KPOINTS", "POSCAR"})
        self.assertFalse(any(p.name == "POTCAR" for p in pack.rglob("*")))
        self.assertFalse(any(self.external.read_bytes() in p.read_bytes() for p in pack.rglob("*") if p.is_file()))
        xml = self.root / "synthetic.xml"
        xml.write_bytes(XML.tostring(xml_fixture(self.atoms)))
        fake = self.root / "mock-vasp"
        fake.write_text('#!/bin/sh\n[ -s POTCAR ] && cp "$FAKE_XML" vasprun.xml\n')
        fake.chmod(0o755)
        for scheduler in ("torque", "pbs", "slurm"):
            script = write_script(pack, scheduler, self.root / f"{scheduler}.sh",
                                  executable=str(fake), results=scheduler)
            subprocess.run(["sh", "-n", str(script)], check=True)
            subprocess.run(["sh", str(script)], cwd=self.root, env=dict(os.environ, FAKE_XML=str(xml)), check=True)
            source = self.root / scheduler / "candidate"
            label = vasp.read_case(source, job, report, self.atoms)
            self.assertEqual(label["energy"], -12.5)
            self.assertEqual(label["xml_sha256"], digest(xml))
            self.assertFalse(any(p.name == "POTCAR" for p in source.rglob("*")))
            ledger = source / "input-hashes"
            ledger.write_text(ledger.read_text().replace(hashes["POTCAR"], "0"*64))
            with self.assertRaisesRegex(ValueError, "hash"):
                vasp.read_case(source, job, report, self.atoms)
        job_variant = vasp.reference_protocol(dict(self.settings, kpoints=None, kspacing=0.7), periodic)
        vasp.write_case(self.root, self.atoms, job_variant, self.settings)
        self.assertIn("\n2 2 2\n", (self.root / "KPOINTS").read_text())


    def test_mixed_species_restore_atom_order_and_verify_charge(self):
        atoms = self.atoms.copy()
        atoms.set_chemical_symbols(["Si", "Ge"])
        settings = {key: value for key, value in self.settings.items() if key not in ("potcar", "potcar_sha256")}
        settings.update(charge=1, ispin=1, valence={"Ge": 4, "Si": 4},
                        potcars={symbol: {"path": str(self.external), "sha256": digest(self.external)}
                                 for symbol in ("Si", "Ge")})
        spec = vasp.reference_protocol(settings, periodic)
        job = vasp.write_case(self.root, atoms, spec, settings)
        self.assertEqual(list(job["asset_hashes"]), ["Ge/POTCAR", "Si/POTCAR"])
        self.assertIn("\nGe Si\n", (self.root / "POSCAR").read_text())
        self.assertIn("\nNELECT = 7\n", (self.root / "INCAR").read_text())
        doc = xml_fixture(atoms, charge=1)
        label = vasp.parse_output(XML.tostring(doc), atoms, spec)
        self.assertEqual(label["atom_ids"], [17, 6])
        np.testing.assert_allclose(label["forces"], [[-.05, 0, .02], [.05, 0, -.02]])
        with self.assertRaisesRegex(ValueError, "charge"):
            vasp.parse_output(XML.tostring(xml_fixture(atoms)), atoms, spec)

    def test_import_run_and_collect_keep_external_asset_out_of_archive(self):
        train = self.root / "train.extxyz"
        write_geometry(train, self.atoms)
        held = self.atoms.copy()
        held.positions[1, 0] += 0.15
        eval_path = self.root / "eval.extxyz"
        write_geometry(eval_path, held)
        held = geometry(eval_path)
        held_label = vasp.parse_output(XML.tostring(xml_fixture(held)), held, self.spec)
        held_label.update(reference_protocol=self.spec, asset_hashes=vasp.asset_hashes(self.settings))
        labels = self.root / "labels.json"
        save(labels, held_label)
        protocol = self.root / "protocol.json"
        save(protocol, self.spec)
        checkpoint = self.root / "starting.pth.tar"
        checkpoint.write_bytes(b"Deliberately unused synthetic checkpoint")
        prepared = import_project(self.root / "project", [train], evaluation=[eval_path], weights=checkpoint,
                                  oracle="vasp", vasp_potcar=self.external, labels=labels,
                                  reference_protocol=protocol, budget=1)
        self.assertFalse(prepared["requires"])
        run = Run.initialize(prepared["config"], self.root / "run")
        self.assertTrue(run.uses_stress)
        self.assertEqual(run.oracle.NAME, "vasp")
        self.assertEqual(run._labeled(run.inventory["evaluation"], self.root / "project")[
                         "evaluation-001-000000"][1]["energy"], -12.5)
        proposal = run.advance()["proposal"]
        self.assertEqual(run.advance(reviewed_plan=proposal)["next"], "run_reference_jobs")
        pack = run.root / "label-pack"
        jobs = load(pack / "report.json")["jobs"]
        dest = self.root / "results" / jobs[0]["id"]
        dest.mkdir(parents=True)
        atoms = geometry(pack / "cases" / jobs[0]["id"] / "geometry.extxyz")
        (dest / "vasprun.xml").write_bytes(XML.tostring(xml_fixture(atoms)))
        (dest / "output.log").write_text("Synthetic VASP output\n")
        (dest / "exit-code").write_text("0\n")
        ledger = jobs[0]["input_hashes"] | {"external/POTCAR": digest(self.external)}
        (dest / "input-hashes").write_text("".join(f"{sha}  {key}\n" for key, sha in ledger.items()))
        outcome = run.collect(dest.parent)
        self.assertEqual(outcome, {"accepted": [jobs[0]["id"]], "pending": [], "failures": {}})
        self.assertEqual(run.collect(dest.parent), outcome)
        self.assertTrue(run.training_plan()["ready"])
        self.assertFalse(any(p.name == "POTCAR" for p in run.root.rglob("*")))
        self.assertTrue((run.root / "labels" / jobs[0]["id"] / "vasprun.xml").exists())
