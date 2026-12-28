# Python API

Import public symbols from `mlip_tune` on Python 3.11 or later. Install the matching [backend dependencies](workflow-guide.md#real-runs) for real models; the built-in replay examples run with ASE and synthetic data.

| Public symbol | Purpose |
| --- | --- |
| `__version__` | Installed MLIPTune release version |
| `Run` | Initialize, resume, and inspect a reproducible workflow |
| `make_example(root, *, recipe=None)` | Generate an offline example project and return its TOML path |
| `prepare_project(output, trajectories, **options)` | Import periodic EXTXYZ files and reference labels, returning output paths |
| `check_config(config)` | Return a static preflight report containing `passed` and `issues` |
| `doctor(config)` | Report installed dependencies, available backends, and reference launchers |
| `write_scheduler_script(bundle, scheduler, output, **options)` | Generate a PBS, Torque, or Slurm script for a frozen label pack |
| `available_backends()` | Map backend names to capability records (`.profiles`, `.supports_stress`) |
| `available_oracles()` | Return supported reference calculator names |
| `available_recipes()` | Return built-in scientific recipe names |
| `grouped_split(records, **options)` | Split connected groups of related records without leakage |
| `Run.execute_stage(stage, **options)` | Run one reviewed handoff stage |
| `archive_run(run, output, **options)`, `restore_run(bundle, destination, **options)` | Pack and restore a Run (selected or all checkpoints) with receipt checks |
| `inspect_legacy_run(source)`, `migrate_legacy_run(source, destination, *, trusted_inventory_sha256)` | Inspect an offline v0.7 Run and copy hardlinked candidates into separate files |
| `TrustPolicy(...).activate()` | Restrict model loading and Run verification inside a compute worker |
| `export_lammps(model, output, **options)` | Convert a trusted MACE checkpoint for a target LAMMPS runtime |
| `export_model(model, output, *, backend, **options)` | Export a trusted model for a supported interface and return its manifest |
| `check_mlmd(config, *, qualification=None)` | Validate [MD inputs](mlmd.md) and model checksums without loading the weights |
| `run_mlmd(config, output, **options)` | Run or resume an MD scan across temperatures and random seeds |
| `scan_dimers(model, **options)`, `validate_irradiation(export_manifest, **options)` | Compute dimer repulsion curves and verify MD/collision evidence |
| `quarantine_feedback(bundle, output, **options)` | Inspect recoil candidate frames and create an isolated review index |
| `irradiation_scope(protocol, **conditions)` | Report recoil parameters that fall outside documented conditions |

See [Run handoffs and MACE export](run-handoffs.md) for complete worker contracts and examples.

## Interfaces for workflow tools

Import these helpers from `mlip_tune.integration` when embedding MLIPTune inside a custom script or scheduler; the caller handles job submission and permissions.

| Function | Contract |
| --- | --- |
| `geometry(path)`, `geometry_id(atoms)`, `unordered_geometry_id(atoms)` | Read a single-frame EXTXYZ with stable integer atom IDs; compute wrapped geometry IDs and order-independent site IDs. |
| `source_groups(record)`, `checked_label(...)` | Normalize provenance groups and verify a label against its structure. |
| `vasp_reference_protocol(settings)`, `parse_vasp_output(xml, atoms, spec, species_order=...)` | Verify periodic VASP PBE runs while keeping species order and the electronic free energy convention. |
| `cp2k_reference_protocol(settings, periodic="XYZ")`, `cp2k_deck(atoms, spec, valence=...)`, `parse_cp2k_output(log, atoms, spec, include_protocol=True)` | Freeze CP2K settings, reproduce input decks, and check parsed logs against the requested protocol. |
| `mace_runtime()`, `development_predictions(run, report)` | Restore MACE import state on exit, and load development frames plus a predictor for a verified candidate. |

All reference helpers keep units consistent (eV, eV/Å, and tensile-positive stress in eV/Å³ ordered `xx yy zz yz xz xy`). Keep labels from different DFT protocols separate. When testing unreleased builds, check the installed package digest.

### Recoil candidate quarantine

An upstream tool such as TDEkit can export one search trajectory as `feedback.json` (up to 4 MiB) plus `candidates.extxyz` (up to 64 MiB). MLIPTune inspects the bundle without importing the upstream library:

```sh
mlip-tune quarantine-feedback /path/to/bundle --output review --json
```

Pass `--manifest-sha256` to check an externally recorded manifest digest, and repeat `--exclude-sha256` to screen out protected run, dataset, trajectory, or geometry IDs. (With an empty exclusion list, cross-project overlap cannot be checked.) Never pass held-out test labels to this command.

The v1 JSON manifest sets `kind="recoil_candidates"`, `schema_version=1`, `split="candidate"`, `dataset_sha256`, and a `frames` list. Each geometry frame holds 2-4096 atoms with only species and Cartesian coordinates (Å) in a right-handed periodic cell. Per-frame metadata lists consecutive zero-based `frame_index`, `source_frame`, `trajectory_sha256`, `run_sha256`, `potential_sha256`, unit Cartesian `direction`, `energy_eV`, `time_fs`, `seed`, `min_distance_A`, nullable `uncertainty_eV_A`, and `reason` (`high_energy`, `short_range`, or `uncertain`, where `uncertain` requires a finite nonnegative uncertainty). Because those annotations come from the producer, confirm them independently before selecting frames.

The new output directory retains both original files plus a `review.json` index marked `status="review_required"`. Frames that share wrapped atomic sites point to the first occurrence via `duplicate_of`. Review each run and trajectory as a group across bundles. Quarantine never assigns a split, spends labeling budget, or moves frames into training; it only prepares candidates for human review. (An intact feedback bundle is rejected by project preparation, though stripped standalone geometry files cannot be detected automatically.)

### Physical coverage

Use `mlip_tune.irradiation_scope(protocol, composition=..., energies_eV=..., time_step_fs=..., steps=..., temperature_K=..., cell_A=...)` to compare planned recoil conditions against a reviewed protocol, passing all search and verification energies and every initial temperature:

- `coverage` checks positive energies and time step against the collision grid.
- `tde_coverage` additionally requires fixed-cell NVE, exact composition and atom counts, duration and time step inside the MD window, temperatures within tolerance, and a matching 3 × 3 initial periodic cell in Å.
- `gaps` lists every condition that is missing or out of range.

If `protocol.md.cell_A` is specified, the pinned MD evidence must carry a matching `md.cell_A`; a dimer box length cannot stand in for a crystal cell, and legacy protocols without lattice vectors cannot confirm full TDE coverage. Even when every parameter matches, `validate_irradiation` still checks the MD and irradiation evidence gates separately; check defect classification, time/size convergence, angular sampling, and statistical uncertainty before quoting a threshold.

## Import and train

Start in an empty directory. The example below runs the periodic synthetic replay and pauses cleanly at plan review:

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

For real data, pass separate sequences of training, development, and independent EXTXYZ files via `trajectories`, `development`, and `evaluation`, along with open labels and (for external held-out sets) the [sealed-evaluation options](prepare.md#register-independent-labels-outside-the-project):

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

With real weights, pass `execute=True` to model-running calls, freeze the plan, and collect accepted labels before training. Once a candidate passes development checks, run `run.validate(evaluation_root="independent-references", execute=True)` for independent evaluation. (Sealed replay also needs `evaluation_root`.)

## Consume a trained checkpoint in ASE

`run.checkpoint_path()` checks the candidate against its training receipt and returns a `Path`, while `run.calculator()` returns a standard ASE `Calculator`. Both default to `admitted_only=True`; pass `admitted_only=False` to inspect a rejected checkpoint (integrity checks still run). Real calculators default to the device frozen in the project config, and you can override it with `run.calculator(device="cpu")` or an available CUDA device.

Attach the calculator to any ASE structure inside the model's chemical domain. Continuing the periodic example above:

```python
from ase.io import read

checkpoint = run.checkpoint_path()
sample = run.sample()["frames"][0]
atoms = read(run.root / "sample" / sample["geometry"])
atoms.calc = run.calculator()
print(checkpoint, atoms.get_potential_energy(), atoms.get_forces().shape)
```

Synthetic replay returns a dummy potential for offline interface checks; a real run loads your trained weights for forces, relaxations, or MD.

## Status and errors

`run.summary()` reads verified stage receipts and reports completed stages, active round, available development/independent metrics, warnings, and the next action. `run.status()` keeps the lower-level format expected by existing callers.

| Exception | When it is raised |
| --- | --- |
| `MLIPTuneError` | Base class for MLIPTune workflow errors |
| `ConfigError` | Invalid configuration or malformed project inputs |
| `StageOrderError` | A prerequisite workflow stage has not finished yet |
| `IntegrityError` | A receipt, artifact, or digest failed verification |
| `GateNotPassedError` | A candidate failed admission, or a campaign ended without an admitted model |

All five inherit from `ValueError`. `check_config()` instead returns structured issues so callers can display every project problem at once.

## Upgrading from 0.7

`mlip-tune`, `matris-workflow`, `Run.advance()`, and the local replay/training APIs continue to work without a platform. Remember that native PyTorch checkpoints can execute Python code on load, so only load models from sources you trust. Export and dimer scans always require a trusted root or external digest.

### Preserve an old Run

The v0.7 trainer hardlinked `train/candidate.*` to the winning epoch under `train/candidates/`, which ordinary archiving rejects. To migrate a stopped v0.7 run, keep the original read-only (or work from a backup), write the inventory outside it, and never use this flow to authorize untrusted uploads:

```python
import json
import mlip_tune as mt

inventory = mt.inspect_legacy_run("old-run")
with open("legacy-review.json", "x", encoding="utf-8") as out:
    json.dump(inventory, out, indent=2)
print(inventory["candidate_links"], inventory["inventory_sha256"])
```

Cross-check the links, file hashes, selected epochs, and receipts against your original research notes (the inventory only identifies bytes, so confirm provenance separately). Record the reviewed `inventory_sha256` outside the Run and pass it into the second step:

```python
import mlip_tune as mt

pin = input("Reviewed inventory SHA-256 ").strip()
run = mt.migrate_legacy_run("old-run", "migrated", trusted_inventory_sha256=pin)
manifest = mt.archive_run(run, "bundle", run_id="local-recovery", checkpoint_policy="all")
print(manifest["stage"], manifest["round"], manifest["test_opened"])
```

The destination must be a new directory outside the original. Migration rechecks the inventory, copies hardlinked files into separate regular files with identical bytes, skips locks and reproducible replay scratch, and validates scientific records without loading any model or opening external evaluation labels.

Key rules and edge cases:

- At least one internal two-name candidate hardlink must exist (earlier copied rounds may already hold two ordinary files matching the receipt); fully copied runs can use ordinary archiving directly.
- Symlinks, external links, other aliases, and previously restored handoffs are rejected. Use `restore_run` with its external manifest digest for transferred runs.
- Completed evaluations remain terminal; keep one shared opening ledger across all copies.
- Multi-round archives verify that adjacent rounds keep main model settings consistent (aside from the parent-linked checkpoint path and digest) and preserve inherited training rows, energy pairs, geometries, and label hashes.
- For v0.7 runs ending in `heldout_pending` after a rejected candidate (single fit or final round of a fixed-length `iterative_md` campaign with `adaptive = false` on every round), the archiver checks exact status and receipt lineage and archives stage `finetune` with `stop_reason="development_gate_failed"`, `test_opened=False`, and `can_continue=False`.
- `summary()` and `status()` need writable lock files; on read-only media, use `inspect_legacy_run` and raw JSON reports, or inspect a verified private copy.

On macOS, migration resolves the destination parent first to handle `/var` vs `/private/var` aliases. Passing `checkpoint_policy="all"` keeps every epoch file; the default `selected_only` retains only the candidate and required committee weights per round (see [checkpoint retention and capacity](run-handoffs.md#checkpoint-retention-and-capacity)).

### Restrict a worker

In automated worker processes, wrap the workflow in `with mt.TrustPolicy(model_root=site, model_sha256=approved_sha).activate():`. The site directory must be operator-controlled and model files read-only. `artifacts` maps approved absolute paths to external SHA-256 digests, `manifest_sha256` pins a Run manifest for restoration, and an empty policy grants no model access. Spawned MD jobs receive only their own checkpoint. [Service environment variables](run-handoffs.md#inputs-and-trust) remain in effect and cannot be overridden by nested policies; legacy migration is disabled inside restricted workers.

### Scientific changes

- A unique MACE head is inferred from metadata; multihead checkpoints require exact case-sensitive names. Only local `ef` fits with explicit `head="Default"` can open a pre-head model whose elemental energies, readouts, and scale/shift are unambiguously single-output. (This fallback does not apply to `efs`, managed workers, multihead replay, or export.)
- Stress fitting requires compatible labels, a 3D periodic cell, and positive `stress_weight`, using tensile-positive ASE stress (`xx yy zz yz xz xy`, eV/Å³). Isotropic NPT requires a stress-capable model.
- Keep connected source groups together and evaluation labels external. New independent reports include `regressions` against the baseline, which can block admission even when absolute gates pass. Migration preserves historical reports under their original rules without granting new DFT, MD, or irradiation approval.

See [Changes in 0.8.0](development.md) for the CPU loading fix and transfer checklist.
