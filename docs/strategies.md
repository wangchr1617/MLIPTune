# Strategy settings

Configure the candidate source, frame selector, and training strategy in your project TOML. In the chloride interface recipe, reaction-state, geometry, and split checks apply to every combination.

| Choice | Available settings |
| --- | --- |
| Candidate source | `plumed` generates restrained windows; `trajectory_pool` imports windows from inventory branches. |
| Frame selection | `pca_fps` picks diverse openings; `committee` filters by force disagreement first, then applies FPS. |
| Training | `target_only` fits selected frames (plus energy-pair anchors); `replay` adds compatible historical labels on the same head; `l2_sp` adds replay plus a penalty on drifting away from starting weights. |
| Trainable layers | `readout`, `last_block`, `last_two_blocks`, or `full` in `[training].profiles`. |

## Committee example

Supply distinct checkpoints with their SHA-256 digests, trained on comparable reference protocols. Calibrate `min_force_std_eV_A` on development structures before spending new DFT budget (the value below is illustrative):

```toml
[selection]
strategy = "committee"
min_force_std_eV_A = 0.20

[[selection.members]]
backend = "mace"
head = "omat_pbe"
weights = "assets/member-a.model"
sha256 = "REPLACE"

[[selection.members]]
backend = "mace"
head = "omat_pbe"
weights = "assets/member-b.model"
sha256 = "REPLACE"
```

For the chloride interface recipe, the score is the largest force-vector standard deviation across the recipe's core atoms, recorded in `select/report.json`. If eligible branches cannot meet the recipe's labeling requirements, selection stops.

## Starting-weight regularization

Add these fields to `[training]` to penalize drift from the pretrained weights. By default, the penalty equals `l2_strength` times the mean squared displacement across trainable parameters:

```toml
[training]
strategy = "l2_sp"
l2_strength = 0.01
profiles = ["last_block"]
```

Compare strategies on the same development split and labeling budget, then run independent validation on the winning candidate before production use.

## Phonon sampling

Start from the [periodic example](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml) with a relaxed XYZ-periodic cell (or supercell if needed). Using the starting model's forces, the sampler builds a finite-difference Hessian, projects out rigid translations, and sorts the remaining Γ-point modes by eigenvalue (zero-based, keeping negative eigenvalues). Each selected mode generates positive and negative displacements around the reference geometry with maximum atomic displacement `amplitude_A`; reserve at least three new labels for the first complete mode:

```toml
[sampling]
strategy = "phonon"
mode_indices = [0, 1]
difference_step_A = 0.01
amplitude_A = 0.05
```

`sample/report.json` logs the seed's residual force and every mode eigenvalue.

### Dynamic committee

In periodic iterative MD, setting at least two distinct `training.ensemble_seeds` enables a dynamic committee. Without a starting committee, round one uses structural PCA/FPS; from round two onward, MLIPTune uses the best checkpoint per seed from the previous round and records exact digests plus candidate disagreements in `select/report.json`. Calibrate a positive `selection.min_force_std_eV_A` on development data (the implicit default is `0.05` eV/Å); FPS then selects diverse frames above that threshold. Without an ensemble, DFT-residual feedback remains available.

```toml
[training]
ensemble_seeds = [42, 73]
batch_size = 2
energy_weight = 0.1
energy_alignment = "mean"

[selection]
strategy = "committee"
min_force_std_eV_A = 0.05
```

## Parallel MD and one-shot fine-tuning

Add at least two inventory branches with distinct IDs and integer `velocity_seed` values (sharing one training seed or using different ones). Each worker loads the baseline potential, draws Maxwell momenta with zero center-of-mass velocity, and runs velocity-Verlet NVE. Selection interleaves top ranks across branches, and the workflow fits one model after collecting the chosen CP2K labels:

```toml
[sampling]
strategy = "parallel_md"
workers = 2
steps = 200
sample_every = 20
timestep_fs = 1.0
temperature_K = 300.0
```

The final integration step is always kept. When running multiple worker processes from Python, wrap the call inside `if __name__ == "__main__":`.

## Fixed-interval iterative MD

Supply one or more inventory branches with distinct `velocity_seed` values and a labeled development set, then set the interval length (`steps`) and maximum number of rounds (`rounds`). Branches share the per-round and total labeling budgets, duplicate geometries reuse one label, and the default `replay` strategy keeps earlier target labels in the training pool:

```toml
[sampling]
strategy = "iterative_md"
rounds = 3
min_rounds = 2
total_label_budget = 12
workers = 1
steps = 200
sample_every = 20
timestep_fs = 1.0
temperature_K = 300.0
min_distance_A = 0.65
max_force_eV_A = 50.0
```

Run `mlip-tune run --run run --execute` from the campaign root. Each interval writes a proposal and CP2K package; continue with `--reviewed-plan` and `--results`. Healthy branches restart from their own endpoints, while an early-stopped branch contributes its safe frames and closes. Combine this with a [dynamic committee](#dynamic-committee) for disagreement filtering or residual feedback for distance-to-development ranking, and see [isotropic NPT sampling](sampling.md#isotropic-npt-sampling) for variable-cell runs.

Before exploring with a newly fitted checkpoint, MLIPTune checks the active branch endpoints and their new energy, force (and, for NPT, pressure) predictions. The continuation receipt records the checkpoint, safety outcome, feedback, remaining budget, and stop reason. In adaptive mode, `min_rounds` delays early stopping upon development admission while respecting budgets, safety limits, and `rounds`. For legacy fixed-interval behavior, set `adaptive = false`. Always launch fresh trajectories with the final checkpoint for production MD.

## MACE multihead replay

When your MACE checkpoint has two compatible heads, assign `[model].head` to your target CP2K labels and set a separate `replay_head` under `[training]`. Both datasets share one optimizer schedule. Pick a trainable profile that updates shared blocks (`last_block` or broader), and keep energy pairs within a single head:

```toml
[training]
strategy = "multihead_replay"
replay_head = "mp_pbe_refit_add"
replay_weight = 0.5
profiles = ["last_block"]
```

List the replay geometries, label paths, and SHA-256 hashes under `replay` in `inventory.json`, using standard label fields plus a `replay_source` object:

| Replay label origin | Required extra fields |
| --- | --- |
| Original reference | Set `energy_quantity` to `electronic_total_energy` or `electronic_free_energy`, `replay_source.kind = "reference"`, and supply `replay_source.method`. |
| Frozen teacher | Set `energy_quantity` to `potential_energy`, `replay_source.kind = "teacher"`, and record `head` and teacher `checkpoint_sha256`. |

Mark compatible prior target labels in the inventory as `data_role: "target"` so they stay on the target head and can serve as anchors. `training-plan` lists per-head frame and pair counts, and the exported MACE checkpoint keeps both heads.

## Strategy diagnostics

Diagnostic commands save PNG, PDF, CSV, and JSON reports based on the strategy stored in the run. Pass `--kind` when more than one diagnostic applies (for example, phonon sampling combined with multihead replay):

| Diagnostic | What it plots |
| --- | --- |
| Phonon | Γ-point frequencies from CP2K, the starting model, and the fitted model in the same cell, with signed errors below. |
| Parallel MD | RMS displacement from each trajectory's start, selected frames, and optional minimum-image distance between two atom IDs. |
| Iterative MD | Error of the starting model and each round's selected checkpoint on the same development set (with final independent scores in JSON when available). |
| Multihead replay | Before/after force-component MAE (and energy-difference MAE, when present) per head against its own training labels. |

```sh
mlip-tune plot diagnostics --run parallel --atom-ids 1 2 --output figures/parallel
mlip-tune plot diagnostics --run iterative --output figures/iterative
mlip-tune plot diagnostics --run replay-run --execute --output figures/multihead
```

For phonon runs, generate the `6N`-displacement CP2K reference package first (pass `--branch` if the inventory has several phonon seeds):

```sh
mlip-tune plot phonon-reference --run phonon --output phonon-reference
while IFS= read -r case_id; do
  sh phonon-reference/run_case.sh "$case_id" "$PWD/phonon-results" cp2k.psmp
done < phonon-reference/case-list.txt
mlip-tune plot diagnostics --kind phonon --run phonon --reference phonon-reference \
  --results phonon-results --execute --output figures/phonon
```

All three spectra share identical displacements and atomic masses, with symmetrized force constants and rigid translations projected out. Negative plotted wavenumbers indicate imaginary frequencies. The CSV records squared mass-weighted mode overlaps used for matching (degenerate mode labels may depend on the eigenvector basis).
