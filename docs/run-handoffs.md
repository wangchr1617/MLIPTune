# Run handoffs and MACE export

When transferring a Run between machines, the compute service holds the model library, provenance receipts, and independent test set, while MLIPTune tracks the labeling budget, committee state, RNG state, and continuation decisions. Fix all physical thresholds before opening the test set; the numerical values below only illustrate the API.

MLIPTune 0.8.0 adds `archive_run` and `grouped_split`. Run the [source split example](source_split.md) first to see how connected trajectories are kept together.

## Inputs and trust

- **Model library:** Point `MLIPTUNE_TRUSTED_MODEL_ROOT` to an operator-controlled directory with real paths (no symlinks, not group/other-writable) containing read-only regular weight files (for example mode `0400`). An optional `MLIPTUNE_TRUSTED_MODEL_SHA256` can further pin the allowed content or stand alone. Examples below use `SITE_MACE_WEIGHT` for a single file path.
- **Artifact map:** A new worker can set `MLIPTUNE_TRUSTED_ARTIFACTS` to a JSON map of approved absolute paths to externally recorded SHA-256 digests. During execution, authorized copies, newly trained checkpoints, and verified restored weights are bound to their paths and digests, and every load re-checks the bytes.
- **Trust boundary:** Never read trust settings from uploaded files, web forms, user environments, or inside an archive. Only trusted worker code should supply `trusted_model_root`, `trusted_model_sha256`, or `trusted_manifest_sha256`. Outside service mode, local users can still load their own checkpoints directly. Export and dimer scans always require authorization. A single MACE head (including lowercase `default`) is inferred automatically; multihead checkpoints require exact case-sensitive `head`.
- **Source grouping:** `mt.grouped_split(records, seed=7)` (or `mlip-tune grouped-split --records records.json --seed 7 --json`) returns `train`, `development`, and `evaluation` ID lists. Each record needs a unique `id` plus at least one of `trajectory_id`, `initial_structure_id`, or `batch_id` (aliases: `trajectory_group`, `initial_configuration_id`, `initial_geometry_id`, `source_batch_id`; `geometry_id` adds a constraint). Overlapping sources merge transitively, and fewer than three independent components raise an error. Keep material classes in `recipe` and explicit split groups in `network`.
- **Reference labels:** Keep atom order and integer `atom_id` on XYZ-periodic Si, and place only accepted open training/development JSON labels in `accepted-open/`. Provide your stress-enabled VASP PBE electronic free energy protocol as `vasp-pbe.json` (or reuse an accepted label with the same protocol). CP2K uses PBE-D3(BJ). Mismatched methods, assets, or energy conventions are rejected.
- **Label schema:** Reused MLIPTune label JSON must contain `geometry_id`, `atom_ids`, `energy`, `forces`, `energy_quantity`, `energy_unit`, `force_unit`, `reference_protocol`, and `asset_hashes` (plus `stress`, `stress_method`, `stress_sign`, `stress_order`, and `stress_unit` for stress labels, using tensile-positive ASE `xx yy zz yz xz xy` in eV/Å³).
- **Sealed test set:** Pass only `test.extxyz` geometries and a prevalidated `seal.json` list (`geometry_id`, relative `label` path, and lowercase 64-hex `label_sha256`) to the training worker. Before mounting the held-out root, atomically record a one-time opening in the service ledger keyed by run, round, parent archive, candidate digest, and test identity, keeping it across failed jobs and archive copies.

## One fit on labeled Si

When every trajectory window already has a compatible target label (plus development and sealed evaluation sets), `prepare` can jump directly to `finetune`. The importer selects `model.task = "efs"` automatically; set `device` to `cpu`, `cuda`, or a visible device like `cuda:1` (synthetic replay uses `cpu`):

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

Inspect every branch and the budget in `run.root / "propose/report.json"`, then save the approved plan as `reviewed.json`. Direct fitting requires all branches, creates no DFT package, and spends zero new labels.

`archive_run` writes `mliptune_run.tar.gz` and `run_manifest.json` into a new directory. Store the manifest digest, archive/parent digests, Run ID, stage, and round through a trusted channel, and supply the corresponding `MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256` on the receiving node:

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

Proceed on an isolated evaluation worker only after `fit["admitted"]` is true and one-time opening is approved, using the manifest digest for `fitted` and `PREPARED_ARCHIVE_SHA256` from `prepared`. Independent scoring terminates the Run whether it passes or fails; export only after a passing score:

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

Reusing `common` and `start` above, pass one seed frame per file (velocity seeds default to 867294, incrementing in input order). This setup budgets at most two labels per round and four total. Without an initial committee, round one uses geometry selection; later rounds inherit fitted members, model digests, seeds, and bootstrap receipts:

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

Within a single worker, review the initial plan, save `reviewed-r1.json`, and step through rounds with these helpers:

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

Execute the frozen DFT jobs under `packet["job_package"]`, then call `reply = collect_round(campaign, "results-r1")`. If `pending` is non-empty, rerun only the missing or failed cases and retry collection. When `next="review_plan"` returns, review the new proposal and call `select_round(campaign, "reviewed-r2.json")`; otherwise stop for the reported `stop_reason` (only `development_target_reached` qualifies for independent scoring).

Across multiple workers, archive after every completed stage and restore on the next node before running one `execute_stage` on the campaign root. If sampling pauses for plan review, keep that working directory, pass the approved plan to the same stage, and archive once selection finishes. Only `finetune` unlocks `sample_select` for the next round; partial `dft_label` collection resumes without double-charging labels, and `validate_export` is terminal.

```sh
python -m mlip_tune stage finetune --bundle prepared --run fit-node \
  --expected-run-id si-01 --expected-round 1 --expected-stage prepare --first \
  --reviewed-plan reviewed.json --execute --archive-output fitted --json
```

`stage --bundle ... --archive-output ...` combines restore, execution, and re-archiving in one worker (`--first` for the initial bundle, `--expected-parent-archive-sha256` thereafter); `archive-run` and `restore-run` are also available separately. The `prepare` CLI accepts `--device`, `--profiles`, `--epochs`, `--batch-size`, `--energy-weight`, `--stress-weight`, `--stress-gate`, `--ensemble-seeds`, `--ensemble-bootstrap`, `--committee-top-fraction`, and `--velocity-seed`, plus `--sampling` pointing to a JSON file with the iterative fields above.

Restore into an empty or new directory. Default extraction caps are 50,000 files, 16 GiB total, and 4 GiB per file (override with `max_files`, `max_bytes`, and `max_file_bytes`). Restore checks the external manifest digest, archive, paths, sizes, hashes, labels, budget, and lineage, rejecting links, unregistered weights, credentials, and `POTCAR` files. For VASP, relocate site assets after transfer with `MLIPTUNE_VASP_POTCAR` (single file) or `MLIPTUNE_VASP_ASSET_ROOT` (directory containing `Si/POTCAR`, etc.); digests remain enforced. Pass `evaluation_root` only at scoring time.

## Checkpoint retention and capacity

By default, `mt.archive_run(run, output, checkpoint_policy="selected_only")` keeps the starting model, active candidate, required committee weights, and every report, receipt, label, and lineage record, while dropping redundant per-epoch checkpoints (including the duplicate epoch copy of a single model's winner). Always load the admitted model via `run.checkpoint_path()`. Omitted paths stay listed in the unchanged training report for traceability but cannot be loaded from the slim archive. Replay runs keep all of their small JSON files.

If you need every epoch file, pass `checkpoint_policy="all"` on the original Run (a restored slim archive cannot later export `"all"`). Both `archive-run` and `stage` accept `--checkpoint-policy selected_only|all`; `restore-run` and `stage --bundle` accept `--max-bytes` as an integer limit on uncompressed bytes (for example `--max-bytes 34359738368` for 32 GiB).

Version 1 manifests add `checkpoint_policy` and `omitted_checkpoints` (mapping omitted `run/.../train/candidates/...` paths to their original SHA-256 digests). Older manifests without both fields require all original files. Every included member lists `path`, `size`, and `sha256` under `files`, so `sum(row["size"] for row in manifest["files"])` gives the exact unpacked size. Use an updated reader for `selected_only` archives.

For planning storage with P profiles, E epochs, and S committee members (`S = 0` for a single fit), budget one input model and one candidate per fitted round, plus all input committee weights, plus `S` output weights (`selected_only`) or `max(1, S) * P * E` epoch weights (`all`), alongside scratch space for packing and extraction. The fitting worker still writes every epoch locally; packing streams large weights into stored gzip blocks without modifying the source directory.

Each frame retains its own source groups and training branches carry their union, so shared sources fail even before all labels arrive. If an adaptive campaign stops in round one, `plot_forces("independent", ...)` uses the starting checkpoint after authorized independent scoring (it cannot open the test set itself).

## LAMMPS and irradiation evidence

```sh
python -m mlip_tune export-lammps --model "$SITE_MACE_WEIGHT" --output exported \
  --interface mliap --accelerator kokkos --dtype float64 --json
```

MACE 0.3.17 converts on CPU, verifying parameter/buffer dtypes and restoring PyTorch's process-wide default dtype on exit (run concurrent conversions in separate processes). Pick `interface` (`libtorch` or `mliap`), `accelerator` (`cpu` or `kokkos`), and `dtype` (`float32` or `float64`). This ML-IAP path requires Kokkos ghost exchange and `cuEquivariance`, with CPU fallback disabled. Outputs are `mace.model-lammps.pt` or `mace.model-mliap_lammps.pt` plus `export_manifest.json` (recording both digests, head, ordered elements, cutoff, and options). Both validation flags start as `false`; verify type mapping, single-point energies, forces, and stress in your actual LAMMPS runtime.

```sh
python -m mlip_tune scan-dimers --model "$SITE_MACE_WEIGHT" \
  --protocol protocol.json --json > curves.json
python -m mlip_tune validate-irradiation --manifest exported/export_manifest.json \
  --protocol protocol.json --evidence evidence.json --json > reviewed-manifest.json
```

`scan_dimers` evaluates isolated-pair `E(r) − E(∞)`, radial force, and central-difference `−dE/dr` without adding ZBL. Screen every unordered pair (including like elements) in your actual `composition`; Si results cannot qualify other elements. Positive repulsion or derivative agreement alone does not prove suitability, and declining repulsion on compression triggers review.

Supply the frozen protocol plus `MLIPTUNE_TRUSTED_EVIDENCE_SHA256` and `MLIPTUNE_TRUSTED_REFERENCE_SHA256`. The Python equivalents are `mt.scan_dimers(model, composition={"Si": 64}, distances_A=grid)` and `mt.validate_irradiation(export_manifest, protocol=protocol, evidence=path, trusted_evidence_sha256=pin, trusted_reference_sha256=reference_pin)`. Failed irradiation validation exits with code 3. The verifier ignores existing pass flags and checks observations directly without executing model code.

```python
from hashlib import sha256
import json
def protocol_sha256(protocol):
    data = json.dumps(protocol, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return sha256(data.encode("utf-8")).hexdigest()
```

| Record | Required evidence |
| --- | --- |
| `protocol.json` | Actual `composition`, strictly increasing positive `distances_A`, `transition_A=[low, high]`, `collision_energies_eV`, `r_start_A`, at least two values each for `dt_fs`, `cell_A`, and `observation_fs`, plus `md` and `tolerances`. Use at least three distances below the transition and three inside it (including endpoints). |
| `evidence.json` | `schema_version=1`, `kind=mace_validation_evidence`, `protocol_sha256`, matching `model_sha256`, `artifact_sha256`, `head`, `interface`, `accelerator`, and `dtype`, plus `md`, `curves`, `reference`, and `collisions`. Every file entry names a sibling regular `file` and its `sha256`. |
| `md` | Protocol settings (`ensemble`, `duration_fs`, `timestep_fs`, `temperature_K`, `temperature_tolerance_K`, `min_distance_A`, `max_force_eV_A`) with per-step `time_fs`, `temperature_K`, `energy_eV`, `min_distance_A`, and `max_force_eV_A` (plus NVE `drift_eV`, or NPT `volume_A3`, `pressure_GPa`, and `max_abs_pressure_GPa`). |
| Independent reference | `schema_version=1`, `kind=dimer_reference`, `method`, `protocol_sha256`, and `pairs` in lexicographic symbol order. Each pair lists `elements`, `points` (`distance_A`, `energy_eV`, `radial_force_eV_A`), and `collisions` (`energy_eV`, `r_min_A`, `outward_crossing_fs`, `peak_force_eV_A`, `kinetic_eV`). Never reuse the tested model as its own reference. |
| Collision trajectories | Each entry specifies `elements`, `energy_eV`, `cell_A`, `dt_fs`, `file`, and `sha256`. For every pair and center-of-mass energy, vary `dt_fs` at the smallest cell and vary `cell_A` at the finest timestep, logging every head-on Velocity Verlet step through all observation times. |
| `tolerances` | Positive limits for `energy_eV`, `radial_force_eV_A`, `derivative_eV_A`, `drift_eV`, `r_min_A`, `outward_crossing_fs`, `peak_force_eV_A`, and `kinetic_eV`. |

Collision CSV files must use the exact header below. Place atom 1 at distance `r_start_A` to the right of atom 0, measuring interaction energy from the initial state. The verifier checks position/velocity/force integration, momentum conservation, energy drift, closest approach, outward crossing, and outgoing kinetic energy:

```text
time_fs,r_A,pair_E_eV,kinetic_eV,delta_E_eV,v0_A_fs,v1_A_fs,F0_eV_A,F1_eV_A,p_total_ASE
```

`md_validated` and `irradiation_validated` are decided independently. Any composition, model, or protocol mismatch rejects both; missing short-range references or convergence runs block irradiation acceptance (inspect `evidence.failures` for details). See [test_irradiation.py](https://github.com/wangchr1617/MLIPTune/blob/main/tests/test_irradiation.py) for a complete software-test example using synthetic elastic collisions.
