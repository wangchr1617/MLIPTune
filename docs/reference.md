# Reference calculations

MLIPTune checks every returned DFT calculation against the frozen geometry, inputs, assets, and protocol. Stick to a single reference protocol for all labels that go into the same fit.

## CP2K

Configure the electronic state under `[cp2k]` in your project TOML:

```toml
[cp2k]
charge = 1
multiplicity = 2
uks = true
```

`charge` is an integer in units of the elementary charge (positive removes electrons), and `multiplicity` is `2S + 1`. The default is a neutral, restricted singlet; omitting `uks` with a multiplicity above 1 enables unrestricted Kohn–Sham automatically, while an unrestricted singlet needs `uks = true` explicitly. Ensure the valence electron count, charge, and multiplicity are mutually consistent (see [CP2K DFT inputs](https://manual.cp2k.org/cp2k-2026_2-branch/CP2K_INPUT/FORCE_EVAL/DFT.html)).

The generated label pack records the electronic state in both its protocol and input decks, and the collector checks the CP2K log for charge, multiplicity, and RKS/UKS before accepting a label. Keep the same protocol across training and independent evaluation sets. (The built-in synthetic example uses a neutral, restricted singlet.)

Use basis sets, potentials, and D3 parameter files from the exact CP2K release that runs your jobs. Whenever you change any reference file, start a new run with the updated checksums and generate a fresh label pack.

### Analytical stress

For three-dimensional periodic cells, add `stress = true` under `[cp2k]` to compute the full analytical stress tensor alongside energy and forces (all k-point, charge, and spin settings continue to apply):

```toml
[cp2k]
periodic = "XYZ"
stress = true
cutoff = 600
rel_cutoff = 60
eps_scf = 1e-8
kpoints = [8, 8, 8]
gamma_centered = true
```

These example parameters were checked on a strained two-atom Si cell; always run k-point and grid convergence checks for a new material. The collector requires exactly one finite, symmetric analytical stress tensor and rejects protocol mismatches. Leaving `stress = false` (or omitting it) preserves the original energy-and-force protocol and label format.

CP2K prints the pressure tensor with compression positive. MLIPTune negates the printed bar or GPa values and converts units to ASE Cauchy stress in eV/Å³, stored in Voigt order `xx, yy, zz, yz, xz, xy` (tensor shear components). Both the protocol and label record units, ordering, sign convention, and analytical method, and log metadata retains CP2K's original printed unit.

In our Si reference check, analytical stress agreed with energy derivatives under both uniform volume scaling and engineering shear, comparing an 8 × 8 × 8 mesh against 6 × 6 × 6 and 10 × 10 × 10 at the strained center. The public [stress tests](https://github.com/wangchr1617/MLIPTune/blob/main/tests/test_cp2k_stress.py) cover parsing and unit conversion.

When training a stress-aware MatRIS or MACE model, use the same CP2K protocol across training, development, and independent labels, and set the stress loss/validation weights inside your MLIPTune project (`[cp2k].stress` only controls the DFT output).

## VASP

VASP supports fixed-geometry reference calculations on fully periodic cells via a licensed site installation. Provide the path and SHA-256 digest of the external PAW potential. When a single combined `POTCAR` covers multiple species, list them in alphabetical POSCAR order in `potcar_elements` and concatenate the file in that exact order:

```toml
oracle = "vasp"

[vasp]
encut = 650
ediff = 1e-8
kpoints = [8, 8, 8]
gamma_centered = true
ismear = 0
sigma = 0.05
ispin = 1
charge = 0
stress = true
potcar = "/licensed/potentials/Si/POTCAR"
potcar_sha256 = "replace-with-the-64-character-sha256"
```

If your protocol targets a reciprocal-space density instead of a fixed mesh, pass `kspacing` (in Å⁻¹) and MLIPTune will derive and freeze an explicit `KPOINTS` mesh for each structure. For separate per-element potentials, add tables such as `[vasp.potcars.Si]` with `path` and `sha256`, and supply per-element reference valence counts for charged runs. The label pack includes `POSCAR`, `INCAR`, `KPOINTS` (when used), and an asset manifest; the launcher verifies the digest on the compute node before invoking VASP, keeping licensed files strictly on that host.

During collection, MLIPTune checks the electronic free energy, electronic convergence, cell and coordinate match, species order, and effective parameters in `vasprun.xml`. With stress enabled, it expects a finite, symmetric tensor from a static `ISIF = 2` calculation, converting pressure-positive kbar to tensile-positive ASE stress in eV/Å³ ordered `xx yy zz yz xz xy` (see the [VASP stress convention](https://vasp.at/wiki/ISIF)).

Starting in 0.8.0, the parser tolerates trailing ASCII spaces on the XML field name `GGA`, provided there is exactly one effective `GGA` entry set to `PE` (matching the `INCAR` echo when present). Duplicate or conflicting entries must be checked against the original inputs and outputs before accepting a label.

For plain PBE protocols, MLIPTune rejects active or ambiguous `IVDW`, `LDAU`, `LHFCALC`, `METAGGA`, `LUSE_VDW`, and `LVDW` flags in either effective parameters or the `INCAR` echo. Dispersion, Hubbard U, and hybrid functionals each require a separate protocol.

Native jobs always write species grouped alphabetically in `POSCAR`. When parsing an external `POSCAR` whose original inputs and PAW digests you have already verified, pass its contiguous species order to `matris_workflow.oracles.vasp.parse_output(payload, atoms, spec, species_order=["Si", "Ge"])` (with `atoms` already ordered the same way and each species appearing in one contiguous block). The parser still checks species counts, PAW valences, cell, and coordinates, returning forces in the supplied atom order.
