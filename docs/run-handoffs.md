# Run handoffs and MACE export

The compute service controls weights, source receipts and access to the independent evaluation set. MLIPTune owns the label budget, committee, random state and continuation decision. Freeze all physical thresholds before evaluation. Numerical choices below illustrate the API.

**Source version.** The 0.7.0 release predates these handoff APIs. Check that your checkout exports `archive_run` and `grouped_split`. Try the [source split example](source_split.md) before preparing labels.

## Inputs and trust

- The worker sets `MLIPTUNE_TRUSTED_MODEL_ROOT` to an operator-controlled directory. Use real paths, no links or group/other writable entries, and read-only regular weights such as mode `0400`. A trusted `MLIPTUNE_TRUSTED_MODEL_SHA256` may stand alone or further restrict the library. `SITE_MACE_WEIGHT` in the examples names one file.
- For approved platform artifacts a new worker can set `MLIPTUNE_TRUSTED_ARTIFACTS` to a JSON map of absolute paths to externally registered SHA-256 digests. The running worker binds each authorized copy, freshly trained checkpoint and registered weight in a verified restore to its own path and digest. Keep the library controls in place. Each load checks the actual bytes.
- Never accept trust settings from an uploaded file, a form, a user-supplied environment or an archive. Only trusted compute code supplies `trusted_model_root`, `trusted_model_sha256` or `trusted_manifest_sha256`. Local operators can still use their own trusted checkpoints through the existing backends outside service mode. Export and dimer scans always require authorization. A single MACE head, including lowercase `default`, is selected automatically. Multihead models require an exact case-sensitive `head`.
- `mt.grouped_split(records, seed=7)` or `mlip-tune grouped-split --records records.json --seed 7 --json` returns ID lists for `train`, `development` and `evaluation`. Each record needs a unique `id` and at least one of `trajectory_id`, `initial_structure_id` or `batch_id`. Aliases include `trajectory_group`, `initial_configuration_id`, `initial_geometry_id` and `source_batch_id`. A matching `geometry_id` adds a constraint. Overlapping sources merge transitively. Fewer than three independent components fail. Keep whole groups in their assigned EXTXYZ splits and retain these source fields. A material class belongs in `recipe`. An inventory `network` remains an explicit split group.
- For XYZ-periodic Si keep atom order and integer `atom_id`. Put only accepted open training and development JSON labels under `accepted-open/`. Supply the original stress-enabled VASP PBE electronic free energy protocol as `vasp-pbe.json`. A complete accepted label with this protocol also works as `reference_protocol`. Preserve original cutoffs, k points and POTCAR hashes. CP2K uses PBE-D3(BJ). Reject incompatible methods, assets or energy definitions. For unverified embedded data, provide clean geometries for new DFT calculations.
- Reuse complete MLIPTune label JSON with `geometry_id`, `atom_ids`, `energy`, `forces`, `energy_quantity`, `energy_unit`, `force_unit`, `reference_protocol` and `asset_hashes`. A stress record also needs `stress`, `stress_method`, `stress_sign`, `stress_order` and `stress_unit`. Use tensile-positive ASE `xx yy zz yz xz xy` in eV/Å³. Verify upstream job and input/output receipts in the service.
- Give the training worker only `test.extxyz` geometries and a prevalidated `seal.json` array. Each entry contains `geometry_id`, `label` and `label_sha256`. Both identifiers are lowercase 64-character hexadecimal digests. The label path is relative to the externally held test root. Before mounting it, atomically reserve one opening in the service ledger against the run, round, parent archive, candidate digest and test identity. Keep this record across failed jobs and archive copies.

## One fit on labeled Si

With a compatible historical target label for every trajectory window, a development split and a sealed evaluation set, `prepare` can lead directly to `finetune`. The importer selects `model.task = "efs"`. Use `cpu`, `cuda` or a visible CUDA device such as `cuda:1`. Synthetic replay uses `cpu`.

```python
import os
from pathlib import Path
import mlip_tune as mt

common = dict(
    development=["dev.extxyz"], evaluation=["test.extxyz"],
    labels="accepted-open", evaluation_manifest="seal.json", sealed_evaluation=True,
    weights=os.environ["SITE_MACE_WEIGHT"], backend="mace", device="cpu",
    oracle="vasp", reference_protocol="vasp-pbe.json", vasp_potcar=os.environ["MLIPTUNE_VASP_POTCAR"],
    budget=2, profiles=["readout"], epochs=1, batch_size=2,
    energy_weight=0.1, stress_weight=50.0, stress_gate=0.01,
)

def start(project, directory):
    check = mt.check_config(project["config"])
    if project["requires"] or not check["passed"]:
        raise ValueError(project["requires"], check["issues"])
    run = mt.Run.initialize(project["config"], directory)
    review = run.execute_stage("prepare", execute=True)
    print(review["proposal"])
    return run

project = mt.prepare_project("si", ["train-a.extxyz", "train-b.extxyz"], **common)
run = start(project, "si-run")
first = mt.archive_run(run, "prepared", run_id="si-01")
```

Stop and review every branch and the budget in `run.root / "propose/report.json"`. Save the approved plan as `reviewed.json`. Direct fitting requires all branches. It creates no sampling or labeling package and spends zero new labels.

`archive_run` writes `mliptune_run.tar.gz` and `run_manifest.json` to a new directory. Record the digest of the actual manifest bytes, the archive and parent digests, Run ID, stage and round through a trusted channel. For each transfer obtain `MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256` from that channel. Import `os` and `mlip_tune as mt` in each new worker.

```python
run = mt.restore_run(
    "prepared", "fit-node", trusted_manifest_sha256=os.environ["MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256"],
    expected_run_id="si-01", expected_round=1, expected_stage="prepare",
    expected_parent_archive_sha256=None,
)
fit = run.execute_stage("finetune", reviewed_plan="reviewed.json", execute=True)
second = mt.archive_run(run, "fitted", run_id="si-01")
print(fit["admitted"], second["labels_spent"])
```

Proceed on an isolated evaluation worker only after `fit["admitted"]` and opening authorization. The trusted manifest digest now belongs to `fitted`. `PREPARED_ARCHIVE_SHA256` is the archive digest for `prepared`. Development and final checks retain matched-geometry errors, applicable radial signs and energy differences, and regressions against the baseline. Independent scoring ends the Run even on failure. Export separately only after successful scoring.

```python
run = mt.restore_run(
    "fitted", "score-node", trusted_manifest_sha256=os.environ["MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256"],
    expected_run_id="si-01", expected_round=1, expected_stage="finetune",
    expected_parent_archive_sha256=os.environ["PREPARED_ARCHIVE_SHA256"],
)
score = run.execute_stage("validate_export", evaluation_root="/sealed/si-01", execute=True)
last = mt.archive_run(run, "scored", run_id="si-01")
if score["passed"]:
    potential = mt.export_lammps(run.checkpoint_path(), "potential", interface="mliap",
                                 accelerator="kokkos", dtype="float64")
```

## Adaptive rounds

Reuse `common` and `start`. Each input file contains one seed geometry. Velocity seeds default to 867294 and increment in input order. The example allows at most two labels per round and four overall. With no initial committee, MLIPTune uses geometry selection first. Later rounds inherit the fitted members, model digests, seeds and bootstrap receipts.

```python
md_project = mt.prepare_project(
    "campaign", ["seed.extxyz"], **common,
    sampling=dict(strategy="iterative_md", rounds=2, min_rounds=2, total_label_budget=4,
                  steps=100, sample_every=10, ensemble="npt", temperature_K=300.0,
                  timestep_fs=0.5, pressure_GPa=0.0, workers=1),
    velocity_seed=42, ensemble_seeds=[3, 5], ensemble_bootstrap=True,
    committee_top_fraction=0.2,
)
campaign = start(md_project, "campaign-run")
```

The following calls share a worker. Review the initial plan and save `reviewed-r1.json` before selection.

```python
def select_round(campaign, reviewed):
    packet = campaign.execute_stage("sample_select", reviewed_plan=reviewed, execute=True)
    if packet.get("next") == "dft_label":
        print(packet["job_package"], packet["selected"])
    return packet

def collect_round(campaign, results):
    ledger = campaign.execute_stage("dft_label", results=results)
    if ledger["pending"]:
        return ledger
    decision = campaign.execute_stage("finetune", execute=True)
    if decision["action"] == "continue":
        return campaign.execute_stage("sample_select", execute=True)
    return decision

packet = select_round(campaign, "reviewed-r1.json")
```

Run the frozen reference jobs under `packet["job_package"]`. Call `reply = collect_round(campaign, "results-r1")`. If `pending` is nonempty, complete only missing or failed jobs and retry collection. For `next="review_plan"`, review the new `proposal` and call `select_round(campaign, "reviewed-r2.json")`. Otherwise stop for the reported `stop_reason`. Only `development_target_reached` qualifies for independent evaluation. Safety, budget or candidate availability may stop the campaign early.

Across workers, archive after each completed stage. Restore on the next worker before calling a single `execute_stage` on the campaign root. When sampling returns a review request, retain the working directory, submit the approved plan to the same stage, then archive the completed selection. Only `finetune` can authorize `sample_select` in the next round. Partial `dft_label` collection can resume without double charging. `validate_export` is terminal.

```sh
python -m mlip_tune stage finetune --bundle prepared --run fit-node \
  --expected-run-id si-01 --expected-round 1 --expected-stage prepare --first \
  --reviewed-plan reviewed.json --execute --archive-output fitted --json
```

`stage --bundle ... --archive-output ...` restores, executes and transfers within one worker. Use `--first` for the initial bundle, then `--expected-parent-archive-sha256`. Separate commands are `archive-run` and `restore-run`. The `prepare` CLI accepts `--device`, `--profiles`, `--epochs`, `--batch-size`, `--energy-weight`, `--stress-weight`, `--stress-gate`, `--ensemble-seeds`, `--ensemble-bootstrap`, `--committee-top-fraction` and `--velocity-seed`. Pass `--sampling` a JSON file containing only the iterative settings shown above. Retain `check_config` and `Run.initialize` checks.

Restore into a new or empty directory. Limits default to 50,000 files, 16 GiB total and 4 GiB per file. Adjust them with `max_files`, `max_bytes` and `max_file_bytes`. Restore verifies the external manifest digest, archive, file paths, sizes, hashes, labels, budget, candidate and committee lineage. Links, unregistered weights, credentials and POTCAR are prohibited. VASP retains only external asset paths and hashes. After relocation set `MLIPTUNE_VASP_POTCAR` for a single file or `MLIPTUNE_VASP_ASSET_ROOT` for a site directory containing entries such as `Si/POTCAR`. The launcher checks each digest. Supply the separate `evaluation_root` only for scoring.

## Checkpoint retention and capacity

`mt.archive_run(run, output, checkpoint_policy="selected_only")` keeps the starting model, the active candidate, the required committee weights, and the full reports, receipts, labels and lineage from every round. The default drops redundant epoch files, including the separate epoch copy of a single model's winner. Use `run.checkpoint_path()` for the admitted model. An omitted path in an unchanged training report identifies the original artifact and cannot be loaded from this archive. Replay keeps all of its small JSON files.

Choose `checkpoint_policy="all"` on the original Run if you will need every epoch file. A restored Run with omitted files cannot produce an `all` archive. For CLI transfers, `archive-run` and `stage` accept `--checkpoint-policy selected_only|all`. Both `restore-run` and `stage --bundle` accept `--max-bytes` as a positive integer count of uncompressed member bytes. For example, `--max-bytes 34359738368` allows 32 GiB. Keep the limit within the allocated storage.

The version 1 manifest adds `checkpoint_policy` and `omitted_checkpoints`. The latter maps each omitted `run/.../train/candidates/...` path to the original SHA-256. Older manifests without both fields require all original files. Every retained member has a `path`, `size` and `sha256` under `files`. Calculate the exact unpacked size from the trusted manifest with `sum(row["size"] for row in manifest["files"])`. Verify the manifest digest independently. Use an updated reader for selected-only archives.

For a fit with P profiles, E epochs and S trained committee members, allow for an input model and an active candidate per fitted round. Add every input committee member, plus S output weights for `selected_only` or `max(1, S) * P * E` epoch weights for `all`. Use S = 0 for a single fit. Add other files and space for both archive and extraction. The fitting worker still writes all epochs locally. Packing verifies every available file, streams large weights into standard stored gzip blocks, and leaves the source intact.

The importer keeps each frame's own source groups and their union on the training branch. Shared sources across splits fail even before all labels arrive. If an adaptive campaign stops in round one, `plot_forces("independent", ...)` uses the campaign's starting checkpoint after authorized independent validation. It cannot open the test set.

## LAMMPS and irradiation evidence

```sh
python -m mlip_tune export-lammps --model "$SITE_MACE_WEIGHT" --output exported \
  --interface mliap --accelerator kokkos --dtype float64 --json
```

MACE 0.3.17 converts on CPU. Conversion checks floating parameters and buffers and restores the caller’s PyTorch default dtype on success or failure. Use a dedicated worker for concurrent jobs because this default is process-wide. Choose `libtorch` or `mliap` as the interface, `cpu` or `kokkos` for the target accelerator, and `float32` or `float64` for the dtype. This ML-IAP path requires Kokkos ghost exchange and cuEquivariance, with CPU fallback disabled. The new directory contains `mace.model-lammps.pt` or `mace.model-mliap_lammps.pt` and `export_manifest.json`. The manifest records both digests, head, ordered element table, cutoff and the three options. Both validation flags start false. Verify the type mapping and compare single-point energy, per-atom forces and stress in the actual target LAMMPS runtime.

```sh
python -m mlip_tune scan-dimers --model "$SITE_MACE_WEIGHT" \
  --protocol protocol.json --json > curves.json
python -m mlip_tune validate-irradiation --manifest exported/export_manifest.json \
  --protocol protocol.json --evidence evidence.json --json > reviewed-manifest.json
```

`scan_dimers` calculates isolated-pair `E(r) − E(∞)`, radial force and central-difference `−dE/dr`. It adds no ZBL correction. Test every unordered pair including like elements in the actual `composition`. Results for Si cannot qualify the entire model element table. Positive repulsion and derivative agreement alone cannot prove suitability. Declining repulsion on compression triggers review.

The worker supplies an independent frozen protocol, `MLIPTUNE_TRUSTED_EVIDENCE_SHA256` and `MLIPTUNE_TRUSTED_REFERENCE_SHA256`. Python equivalents are `mt.scan_dimers(model, composition={"Si": 64}, distances_A=grid)` and `mt.validate_irradiation(export_manifest, protocol=protocol, evidence=path, trusted_evidence_sha256=pin, trusted_reference_sha256=reference_pin)`. The function returns a fresh manifest. An unsuccessful irradiation check has CLI status 3. The verifier ignores existing flags and checks observations without executing model code.

```python
from hashlib import sha256
import json
def protocol_sha256(protocol):
    data = json.dumps(protocol, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return sha256(data.encode("utf-8")).hexdigest()
```

| Record | Required evidence |
| --- | --- |
| `protocol.json` | Actual element counts in `composition`, strictly increasing positive `distances_A`, `transition_A=[low, high]`, `collision_energies_eV`, `r_start_A`, at least two values each for `dt_fs`, `cell_A` and `observation_fs`, plus `md` and `tolerances`. Use at least three distances below the transition and three within it including its endpoints. |
| `evidence.json` | `schema_version=1`, `kind=mace_validation_evidence`, `protocol_sha256`, and matching `model_sha256`, `artifact_sha256`, `head`, `interface`, `accelerator` and `dtype`. Include `md`, `curves`, `reference` and `collisions`. Every file record has a sibling regular `file` and its `sha256`. |
| `md` | Protocol settings `ensemble`, `duration_fs`, `timestep_fs`, `temperature_K`, `temperature_tolerance_K`, `min_distance_A`, `max_force_eV_A`. Supply `time_fs`, `temperature_K`, `energy_eV`, `min_distance_A` and `max_force_eV_A` at every step. Add an NVE `drift_eV` limit or NPT `volume_A3`, `pressure_GPa` and `max_abs_pressure_GPa` as applicable. |
| Independent reference | `schema_version=1`, `kind=dimer_reference`, `method`, `protocol_sha256`, `pairs` in lexicographic element-symbol order. Each pair has `elements`, `points` and `collisions`. Each point has `distance_A`, `energy_eV` and `radial_force_eV_A`. Each collision has `energy_eV`, `r_min_A`, `outward_crossing_fs`, `peak_force_eV_A` and `kinetic_eV`. Obtain independent accepted reference values. Never reuse the tested model as its own reference. |
| Collision trajectories | Each `collisions` entry has `elements`, `energy_eV`, `cell_A`, `dt_fs`, `file` and `sha256`. For every pair and centre-of-mass energy, vary the timestep at the smallest cell and vary the cell at the finest timestep. Include every head-on Velocity Verlet step through all observation times. |
| `tolerances` | Positive limits for `energy_eV`, `radial_force_eV_A`, `derivative_eV_A`, `drift_eV`, `r_min_A`, `outward_crossing_fs`, `peak_force_eV_A` and `kinetic_eV`. |

Use the exact CSV header below. Initially place atom 1 to the right of atom 0, separated by `r_start_A`, with interaction energy measured from the initial state. The verifier checks integration of positions and velocities against forces, momentum, energy drift, closest approach, outward crossing and outgoing kinetic energy.

```text
time_fs,r_A,pair_E_eV,kinetic_eV,delta_E_eV,v0_A_fs,v1_A_fs,F0_eV_A,F1_eV_A,p_total_ASE
```

The verifier computes `md_validated` and `irradiation_validated` independently. A composition, identity or protocol mismatch rejects both. Missing independent short-range references or convergence data prevent irradiation acceptance. Inspect `evidence.failures` for reasons. The [elastic collision regression](https://github.com/wangchr1617/MLIPTune/blob/main/tests/test_irradiation.py) demonstrates the complete format using software test data.
