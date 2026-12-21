# Reference calculations

MLIPTune checks reference results against the frozen geometry, inputs, assets, and protocol. Choose one protocol for the labels used in a fit.

## CP2K

Set the electronic state in the project TOML alongside the existing CP2K settings.

```toml
[cp2k]
charge = 1
multiplicity = 2
uks = true
```

Charge is an integer in units of the elementary charge. A positive value removes electrons. Multiplicity is `2S + 1`. MLIPTune defaults to a neutral, restricted singlet. When `uks` is omitted, a multiplicity above one enables unrestricted Kohn–Sham. Set `uks = true` explicitly for an unrestricted singlet. The valence electron count, charge, and multiplicity must agree. [CP2K DFT inputs](https://manual.cp2k.org/cp2k-2026_2-branch/CP2K_INPUT/FORCE_EVAL/DFT.html)

The label pack records the electronic state in its protocol and input decks. Collection checks the CP2K log for charge, multiplicity, and RKS or UKS before accepting a label. Use the same reference protocol for training labels and independent holdouts. The synthetic example uses a neutral, restricted singlet.

Use the basis, potential, and D3 parameter files from the CP2K release that will run the jobs. If you change a reference file, initialize a new run with the new checksums and prepare a new label pack.

### Analytical stress

Set `stress = true` under `[cp2k]` to request the full analytical tensor with
the usual energy and forces. This option applies to three-dimensional periodic
cells. The existing k-point, charge, and spin settings still apply.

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

The example settings were checked on a strained two-atom Si cell. Check mesh
and grid convergence for each new system. Collection requires one complete,
finite, symmetric analytical stress tensor and rejects mismatched protocols.
The archived energy/force protocol and label format also work with
`stress = false` or when the option is omitted.

CP2K writes the pressure tensor, with compression positive. MLIPTune converts
the printed bar or GPa values to ASE Cauchy stress in eV/Å³ by changing the sign
and converting the units. Labels use Voigt order `xx, yy, zz, yz, xz, xy`.
The shear entries are tensor components. The protocol and label record the
units, order, convention, and analytical method. The observed log metadata also
records the original CP2K unit.

The Si reference check compares analytical stress with the energy derivative
under a uniform change in volume and under a nonzero engineering shear. It
compares the 8 × 8 × 8 mesh with 6 × 6 × 6 and 10 × 10 × 10 at the strained
center. The maintainers archive the original logs, tolerances and frozen input decks
separately. The public [stress tests](https://github.com/wangchr1617/MLIPTune/blob/main/tests/test_cp2k_stress.py) exercise stress parsing and conversion.

For a stress-aware MatRIS or MACE run, use the same CP2K protocol for training,
development, and independent reference labels. Set the stress training and
validation weights in the MLIPTune project. The CP2K key only controls the
reference output.

## VASP

VASP supports fixed-geometry labels for fully periodic cells. Run it through
a licensed site installation. Set a path and SHA-256 for its external PAW
potential. For a combined file with several elements, set `potcar_elements` to the
alphabetical POSCAR species order and assemble the external file in that order.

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

Use `kspacing` in Å⁻¹ instead of an explicit grid if the reference protocol uses
a reciprocal-spacing target. MLIPTune derives and freezes an explicit mesh
in KPOINTS for each structure. For per-element assets, use tables such as
`[vasp.potcars.Si]` with `path` and `sha256`. Supply the reference valence by
element for charged runs. The pack contains POSCAR, INCAR and KPOINTS when
applicable, plus an asset manifest. The runner verifies the asset digest on the
compute site before launching VASP. Keep the licensed files on that site.

Collection checks the electronic free energy, converged electronic step,
coordinate and cell identity, species order, and effective settings in
`vasprun.xml`. With stress enabled it requires the finite, symmetric tensor
from a static `ISIF = 2` run. It converts pressure-positive kbar to
tension-positive ASE stress in eV/Å³, ordered `xx yy zz yz xz xy`.
See the [VASP stress convention](https://vasp.at/wiki/ISIF).

In the development collector, the XML field name `GGA` may have trailing ASCII spaces. The effective parameters must still contain exactly one such field with value `PE`. If the INCAR echo includes it, it must agree. For duplicate or conflicting entries, verify the original inputs and output together before accepting the label.

For plain PBE, the parser rejects active or ambiguous `IVDW`, `LDAU`, `LHFCALC`, `METAGGA`, `LUSE_VDW` and `LVDW` settings in effective parameters or in the INCAR echo. A PBE calculation with dispersion, a Hubbard correction or a hybrid functional needs a separate reference protocol.

Native VASP jobs use the alphabetically grouped order from the frozen POSCAR. For an external POSCAR verified against its original input and PAW digests, pass its actual contiguous groups to `matris_workflow.oracles.vasp.parse_output(payload, atoms, spec, species_order=["Si", "Ge"])`. The symbols in `atoms` must already follow that order. Each species can occur in only one group. The parser still checks XML species and counts, PAW valences, cell and coordinates, and returns forces in the supplied atom order. The argument cannot authenticate an external input file.
