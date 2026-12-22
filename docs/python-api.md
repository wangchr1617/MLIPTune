# Python API

Import from `mlip_tune` in Python 3.11 or later. Install the
[backend dependencies](workflow-guide.md#real-runs) for real model calculations.
The bundled replay examples use ASE and synthetic references.

| Public symbol | Purpose |
| --- | --- |
| `__version__` | Installed MLIPTune release version |
| `Run` | Initialize, resume, and inspect an auditable workflow |
| `make_example(root, *, recipe=None)` | Create a runnable offline example and return its project TOML path |
| `prepare_project(output, trajectories, **options)` | Import periodic EXTXYZ files and references and return artifact paths |
| `check_config(config)` | Return a static preflight report with `passed` and `issues` |
| `doctor(config)` | Report runtime dependencies, backend availability, and the reference launcher |
| `write_scheduler_script(bundle, scheduler, output, **options)` | Write a PBS, Torque, or Slurm script for a frozen reference package |
| `available_backends()` | Map backend names to capability records, including `.profiles` and `.supports_stress` |
| `available_oracles()` | Return the supported reference-oracle names |
| `available_recipes()` | Return the supported scientific recipe names |
| `grouped_split(records, **options)` | Split connected groups of related observations |
| `Run.execute_stage(stage, **options)` | Perform one reviewed scientific handoff |
| `archive_run(run, output, **options)`, `restore_run(bundle, destination, **options)` | Transfer selected or all checkpoints and verify the Run receipt |
| `inspect_legacy_run(source)`, `migrate_legacy_run(source, destination, *, trusted_inventory_sha256)` | Check an offline v0.7 Run and copy verified candidate hardlinks into separate files |
| `TrustPolicy(...).activate()` | Restrict model loading and Run authentication in a compute worker |
| `export_lammps(model, output, **options)` | Convert a trusted MACE checkpoint for the chosen LAMMPS runtime |
| `scan_dimers(model, **options)`, `validate_irradiation(export_manifest, **options)` | Measure dimer curves and verify MD and collision evidence |
| `quarantine_feedback(bundle, output, **options)` | Check candidate geometries and produce a private review index |
| `irradiation_scope(protocol, **conditions)` | Report where a requested recoil is outside documented conditions |

See [Run handoffs and MACE export](run-handoffs.md) for the worker contract and examples.

## Interfaces for workflow tools

Import the following names from `mlip_tune.integration`. A client supplies
its own scheduler and permission checks. Drivers for standalone Python, CLI
and other platforms can consume the same periodic references.

| Function | Contract |
| --- | --- |
| `geometry(path)`, `geometry_id(atoms)`, `unordered_geometry_id(atoms)` | Read one EXTXYZ geometry with stable integer atom IDs. Compute a wrapped ID and a site ID independent of atom numbering. |
| `source_groups(record)`, `checked_label(...)` | Normalize split provenance and check a reference against the corresponding atoms. |
| `vasp_reference_protocol(settings)`, `parse_vasp_output(xml, atoms, spec, species_order=...)` | Verify a periodic VASP PBE reference. Preserve the requested species order and electronic free energy convention. |
| `cp2k_reference_protocol(settings, periodic="XYZ")`, `cp2k_deck(atoms, spec, valence=...)`, `parse_cp2k_output(log, atoms, spec, include_protocol=True)` | Freeze the CP2K settings, reproduce the input, and verify observed settings against the requested reference. |
| `mace_runtime()`, `development_predictions(run, report)` | Restore MACE import state on exit and, in an authorized worker, obtain development frames and a predictor for a verified candidate. |

Reference tools must preserve units (eV, eV/Å, tensile stress in eV/Å³ in
xx, yy, zz, yz, xz, xy order). Keep labels from different electronic protocols
separate. Verify the installed artifact digest when testing unreleased builds.

### Recoil candidate quarantine

An optional producer such as TDEkit can supply one search trajectory as
`feedback.json` (up to 4 MiB) and `candidates.extxyz` (up to 64 MiB).
No consumer-side import of the producer is required.

```sh
mlip-tune quarantine-feedback /path/to/bundle --output review --json
```

Supply `--manifest-sha256` to check a separately obtained sidecar digest.
Repeat `--exclude-sha256` for protected run, dataset, trajectory and geometry
identities supplied through metadata alone. An empty exclusion list provides
no cross-project overlap check. Never pass test labels to this command.

The v1 JSON object has `kind="recoil_candidates"`, `schema_version=1`,
`split="candidate"`, `dataset_sha256` and a `frames` list. The geometry
file contains only species and Cartesian positions in Å (2–4096 atoms per frame) with a right-handed
periodic lattice. For each frame, record a consecutive zero-based `frame_index`,
original `source_frame`, `trajectory_sha256`, `run_sha256`, `potential_sha256`,
unit Cartesian `direction`, `energy_eV`, `time_fs`, `seed`, `min_distance_A`,
`uncertainty_eV_A` (nullable) and a `reason` of `high_energy`, `short_range`
or `uncertain`. Uncertain frames need a finite nonnegative uncertainty.
The reason, seed and uncertainty are producer annotations. Verify them
independently before selection.

The new directory preserves both original files and a `review.json` index
with `status="review_required"`. Frames with repeated wrapped atomic sites
carry `duplicate_of` pointing to the first frame. Keep each run and trajectory
together when reviewing candidates across bundles. The intact bundle cannot
be passed directly to project preparation. The importer cannot detect
metadata stripped from an arbitrary geometry file. It never assigns a split,
spends a label budget or promotes data to training. Subsequent selection and
labelling require a separate review and budget decision.

### Physical coverage

Call `mlip_tune.irradiation_scope(protocol, composition=..., energies_eV=...,
time_step_fs=..., steps=..., temperature_K=..., cell_A=...)` to compare a
requested recoil with the reviewed parameter domain. Include both search
and verification energies and every initial thermal temperature.
`coverage` compares positive energies and time step with the collision grid.
`tde_coverage` also requires the fixed-cell NVE ensemble, exact composition and counts, a duration and
step within the MD window, temperatures in the MD tolerance, and a matching
3 × 3 initial periodic cell in Å. Check `gaps` for missing conditions.
If `protocol.md.cell_A` is supplied, the independently pinned MD evidence
must include matching `md.cell_A`. A dimer box length cannot substitute for
the crystal cell. Legacy protocols without crystal vectors cannot attest
full TDE conditions.

Even full parameter coverage leaves two independent gates in
`validate_irradiation` for MD and irradiation evidence. Confirm defect
classification, elapsed-time and cell-size convergence, angular sampling
and statistical uncertainty before interpreting a threshold.

## Import and train

Start in a clean working directory. The steps below use periodic synthetic
replay and a guided handoff for plan review.

```python
from mlip_tune import Run, check_config, make_example

config = make_example("demo", recipe="periodic")
preflight = check_config(config)
if not preflight["passed"]:
    raise ValueError(preflight["issues"])

run = Run.initialize(config, "run")
proposal = run.advance()
reviewed = run.advance(reviewed_plan=proposal["proposal"])
assert reviewed["next"] == "review_validation"
assert run.validate()["passed"]

summary = run.summary()
print(summary["stages"])
print(summary["development"]["metrics"])
```

For your own structures, pass separate training, development, and independent
EXTXYZ files. `trajectories`, `development`, and `evaluation` each accept
a sequence of filenames. Provide open reference labels and follow the
[sealed-evaluation instructions](prepare.md#register-independent-labels-outside-the-project)
for independent references.

```python
from mlip_tune import prepare_project

project = prepare_project(
    "silicon-project",
    ["training.extxyz"],
    development=["development.extxyz"],
    evaluation=["independent.extxyz"],
    labels="references",
    valence={"Si": 4},
    sealed_evaluation=True,
)
print(project["config"])
```

With real weights, pass `execute=True` to operations that run the model. Freeze
the plan and collect accepted references before training. Use
`run.validate(evaluation_root="independent-references", execute=True)` when
the admitted real candidate is ready for independent evaluation. Sealed
replay also requires an external `evaluation_root`.

## Consume a trained checkpoint in ASE

`run.checkpoint_path()` verifies the published checkpoint against the
training receipt and returns its `Path`. `run.calculator()` returns a
standard ASE `Calculator`. Both default to `admitted_only=True`. An explicit
`admitted_only=False` allows diagnostic access to a rejected checkpoint and
still checks integrity. For real models, the calculator defaults to the
device frozen in the project's model settings. Override it with
`run.calculator(device="cpu")` or an available CUDA device.

Attach the calculator to an ASE structure in its supported chemical domain.
The following continues the periodic example with a published sampled frame.

```python
from ase.io import read

checkpoint = run.checkpoint_path()
sample = run.sample()["frames"][0]
atoms = read(run.root / "sample" / sample["geometry"])
atoms.calc = run.calculator()
print(checkpoint, atoms.get_potential_energy(), atoms.get_forces().shape)
```

Replay supplies a synthetic potential for offline interface tests. A real
calculator loads the selected weights for subsequent ASE force, relaxation,
or molecular dynamics calls. The short replay is a software test.

## Status and errors

`run.summary()` uses checked stage receipts, reporting completed stages,
the active campaign round, development and independent metrics when available,
warnings, and the next workflow action. The lower-level `run.status()`
retains the detailed status format used by existing callers.

| Exception | When to catch it |
| --- | --- |
| `MLIPTuneError` | Base class for MLIPTune workflow errors |
| `ConfigError` | Malformed configuration or invalid project inputs |
| `StageOrderError` | Missing a prerequisite workflow stage |
| `IntegrityError` | A frozen receipt, artifact, or digest fails verification |
| `GateNotPassedError` | A checkpoint exists and failed admission, or a campaign has no admitted final candidate |

All of these classes inherit from `ValueError`. `check_config()` returns
structured issues for project errors so callers can show them together.

## Upgrading from 0.7

The existing `mlip-tune` and `matris-workflow` commands, `Run.advance()`, and
the local replay and training APIs work without a platform. Local native
checkpoints can execute Python during loading. Use only models whose origin
you trust. Export and dimer scans always need a trusted root or an external digest.

### Preserve an old Run

The v0.7 trainer hardlinked `train/candidate.*` to the selected epoch in
`train/candidates/`. Ordinary archives reject links. Use the following steps
on a stopped, operator-owned original or trusted backup. Keep its original
directory read-only and write the review file outside it. Never use this
procedure to authorize an upload.

```python
import json
import mlip_tune as mt

inventory = mt.inspect_legacy_run("old-run")
with open("legacy-review.json", "x", encoding="utf-8") as out:
    json.dump(inventory, out, indent=2)
print(inventory["candidate_links"], inventory["inventory_sha256"])
```

Compare the links, file hashes, selected epochs and receipts with your
original research records. A historical manifest is optional. The inventory
identifies bytes, so confirm provenance separately. Record the reviewed
`inventory_sha256` outside the Run. Supply that value in a second step.

```python
import mlip_tune as mt

pin = input("Reviewed inventory SHA-256 ").strip()
run = mt.migrate_legacy_run("old-run", "migrated", trusted_inventory_sha256=pin)
manifest = mt.archive_run(run, "bundle", run_id="local-recovery", checkpoint_policy="all")
print(manifest["stage"], manifest["round"], manifest["test_opened"])
```

The destination must be new and outside the original. Migration rechecks
the inventory, creates separate files with unchanged contents, and verifies
the scientific records before publication. It omits locks and reproducible
replay scratch. It never loads a native checkpoint or opens external evaluation
labels. A copied earlier round may already contain two ordinary files. Both
must match the selected epoch and receipt. At least one internal two-name
candidate link is required. Use ordinary archiving for a fully copied Run.
Symlinks, external links, other aliases and previously restored handoffs are
rejected. For a transferred Run use `restore_run` with its externally recorded
manifest digest and parent identity. Completed evaluations stay terminal.
Keep any independent opening ledger across all copies.

Every multi-round archive checks that adjacent rounds preserve the main
model settings except for the checkpoint path and digest, which follow
the verified parent. It also checks inherited training rows, energy pairs,
geometries and label hashes. Adaptive budgets, feedback and committee
membership can still evolve under the existing rules.

If v0.7 wrote `heldout_pending` after rejecting a candidate, the offline
archiver checks the exact status and its training receipt. This applies to
a single fit or the final interval of a complete fixed-length `iterative_md`
campaign. Supply the campaign root. Every interval must explicitly set
`adaptive = false`. The earlier intervals must be admitted and unevaluated.
Sampling, model settings, development and independent identities, thresholds,
inherited checkpoints and historical labels must agree across intervals.
Any continuation decision, detached child or premature status is rejected.

The development gates must have failed or a protected regression must
reproduce from the frozen diagnosis, scores and thresholds. The archived stage is
`finetune` with `stop_reason="development_gate_failed"`, `test_opened=False`
and `can_continue=False`. The saved status remains readable. Further stages
and managed restoration are blocked. For any unknown format keep the original
and read its JSON reports offline without changing receipts or opening labels.
`summary()` and `status()` require writable lock files. On read-only media
use `inspect_legacy_run` and the original reports or review a verified private copy.

Migration resolves the destination parent before checking file membership, including the macOS aliases `/var` and `/private/var`. The example requests `all` to preserve every epoch file. The default `selected_only` keeps the candidate and required committee for every round. See [checkpoint retention and capacity](run-handoffs.md#checkpoint-retention-and-capacity).

### Restrict a worker

A trusted worker can use `with mt.TrustPolicy(model_root=site,
model_sha256=approved_sha).activate():` around its complete operation. The
site directory must be controlled by the operator and the model read-only.
`artifacts` maps approved absolute paths to external SHA-256 digests.
`manifest_sha256` pins the Run manifest for restoration. An empty policy
grants no model access. Spawned MD jobs receive only their own checkpoint.
The [worker environment settings](run-handoffs.md#inputs-and-trust)
remain supported and cannot be overridden by a nested policy. Use one policy
per worker, supplied independently of user inputs. Local legacy migration is
disabled in restricted workers.

### Scientific changes

- A unique MACE head is inferred from metadata. For multiple heads use the
  exact case-sensitive name. Only local `ef` with explicit `head="Default"`
  can open a pre-head model when the elemental energies, readouts and any
  scale or shift are unambiguously single-output. This exception excludes
  missing-head guesses for `efs`, managed workers, multihead replay and export.
- MatRIS and MACE retain energy and force fitting. Stress fitting requires
  compatible labels, a three-dimensional periodic cell and positive
  `stress_weight`. Stress uses ASE tensile-positive `xx yy zz yz xz xy` in
  eV/Å³. Isotropic NPT requires a stress-capable model.
- Keep connected source groups together and evaluation labels external.
  New independent reports include `regressions` against the baseline. A
  regression can block admission even if the absolute gates pass. Migration
  preserves historical reports under their original rules. It confers no new
  DFT, MD or irradiation approval. See [handoffs](run-handoffs.md) for direct
  fitting with complete reference records and review at each MD round.

The proposed next version is **0.8.0** for the additional APIs and stricter
scientific checks. This guide does not change the installed version.
