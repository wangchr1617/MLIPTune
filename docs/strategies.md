# Strategy settings

Choose a candidate source, a frame selector, and a training strategy in the project TOML. The chloride interface recipe applies its reaction-state, geometry, and split checks to all choices.

| Decision | Settings |
| --- | --- |
| Candidate source | `plumed` generates restrained windows. `trajectory_pool` imports windows listed in the inventory's branches. |
| Frame selection | `pca_fps` selects diverse openings. `committee` first filters by force disagreement and then applies FPS to eligible openings. |
| Training | `target_only` fits selected frames and the anchors required by their energy pairs. `replay` also trains on the compatible historical labels in the inventory using the same model head. `l2_sp` adds replay and penalizes changes from the starting weights. |
| Trainable layers | Choose `readout`, `last_block`, `last_two_blocks`, or `full` in `[training].profiles`. |

## Committee example

Provide distinct, trusted checkpoints and their SHA-256 hashes. Use committee members trained for comparable reference targets. Choose a force-disagreement threshold on development structures before spending the reference budget. The number below is illustrative.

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

The chloride interface score is the largest vector standard deviation of the committee forces over recipe-defined core atoms. Selection records the scores in `select/report.json`. If eligible branches cannot support the recipe's labeling requirements, selection stops.

## Starting-weight regularization

Merge these settings into the existing training table. The regularization term is the mean squared parameter displacement over the trainable weights, multiplied by `l2_strength`.

```toml
[training]
strategy = "l2_sp"
l2_strength = 0.01
profiles = ["last_block"]
```

Compare strategies on the same development split and reference-label budget. Run independent validation on the admitted checkpoint before production use.

## Phonon sampling

Use the [periodic example](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml) with a relaxed XYZ-periodic cell. Supply a supercell if the desired distortions require one. The sampler builds a finite-difference Hessian from the starting model's forces, projects out rigid translations, and sorts the remaining Γ-point modes by eigenvalue. Indices are zero-based. Negative eigenvalues are retained. Each selected mode uses the reference geometry and both displacement signs. The maximum atomic displacement is `amplitude_A`; allow at least three new reference labels for the first complete mode.

```toml
[sampling]
strategy = "phonon"
mode_indices = [0, 1]
difference_step_A = 0.01
amplitude_A = 0.05
```

The seed's residual force and each mode eigenvalue are recorded in `sample/report.json`.


### Dynamic committee

In a periodic iterative MD campaign, set at least two distinct `training.ensemble_seeds`.
Round one uses structural PCA and FPS when no starting committee is supplied. From round two,
the workflow uses the previous round's best checkpoint for each seed. The selection report
records the exact checkpoint hashes and the maximum force disagreement per candidate.
Use a positive `selection.min_force_std_eV_A` calibrated on development data. The implicit
threshold for a dynamic committee is 0.05 eV/Å. FPS picks diverse frames among those above
the threshold. The existing DFT-residual feedback mode remains available without an ensemble.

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

Add at least two inventory branches with distinct IDs and integer `velocity_seed` values. They can reference the same seed geometry or different seeds within the training split. Each worker loads the frozen baseline potential, initializes Maxwell-distributed momenta with zero net momentum, and runs velocity-Verlet NVE dynamics. Candidate selection interleaves ranks across branches. The workflow fits one batch after collecting the chosen CP2K labels.

```toml
[sampling]
strategy = "parallel_md"
workers = 2
steps = 200
sample_every = 20
timestep_fs = 1.0
temperature_K = 300.0
```

The last integration step is always recorded. A Python caller that starts several worker processes should invoke the workflow inside an `if __name__ == "__main__":` block.

## Fixed-interval iterative MD

Use one or more inventory branches with distinct `velocity_seed` values and labeled development structures. Set the number of MD steps per update and a maximum number of intervals. Branches share the label budget per interval and across the campaign. Repeated geometries use one reference label. With the default training strategy `replay`, earlier target labels stay in the training pool.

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

Use `mlip-tune run --run run --execute` from the same campaign root. Each interval publishes its current proposal and CP2K package. Use `--reviewed-plan` and `--results` to continue. Each healthy branch restarts from its own endpoint. A branch that stops early contributes its safe frames and stays closed in later rounds. With a [dynamic committee](#dynamic-committee), force disagreement filters candidates. With residual feedback, the selection report includes the geometric order and distance to compatible development frames. See the [isotropic NPT guide](sampling.md#isotropic-npt-sampling) for variable-cell sampling.

Before using a fitted checkpoint for exploration, the workflow checks the active branch endpoints and its new energy and force predictions. NPT also checks pressure. The continuation receipt records the checkpoint, branch safety, feedback, remaining label budget, and stop reason. In adaptive mode, `min_rounds` delays stopping on development admission. The budget, safety checks, and maximum number of rounds still apply. Run `validate` with the authorized evaluation root after development admission and campaign completion. For fixed-interval legacy behavior, set `adaptive = false`. Use a fresh trajectory with the frozen final checkpoint for production MD.

## MACE multihead replay

Supply a MACE checkpoint containing both named heads. Use `[model].head` for target CP2K labels and select a distinct replay head in the training table. Both datasets enter one optimizer schedule. Keep an interaction block or the full model trainable to adapt the shared representation. Energy pairs are evaluated within a single head.

```toml
[training]
strategy = "multihead_replay"
replay_head = "mp_pbe_refit_add"
replay_weight = 0.5
profiles = ["last_block"]
```

Add the replay geometries, label paths, and label SHA-256 values to `inventory.json` under `replay`. Use the regular label fields for energy, forces, stable atom IDs, geometry ID, and units. Add a `replay_source` object inside each label:

| Replay label | Additional label settings |
| --- | --- |
| Original reference | Set `energy_quantity` to `electronic_total_energy` or `electronic_free_energy`. Set `replay_source.kind` to `reference` and supply `replay_source.method`. |
| Frozen teacher | Set `energy_quantity` to `potential_energy`. Set `replay_source.kind` to `teacher` and record the replay `head` and teacher `checkpoint_sha256`. |

Mark compatible prior target labels in the inventory as `data_role: "target"`. Those labels stay on the target head and may supply CP2K anchors. The training plan shows the head assignment and the force-frame and energy-pair counts for each head. The exported MACE checkpoint retains both heads.

## Strategy diagnostics

All diagnostics export PNG, PDF, CSV, and a JSON report. The command uses the strategy in the frozen run. Use `--kind` when a run supports more than one diagnostic, such as phonon sampling with multihead replay.

| Diagnostic | What to inspect |
| --- | --- |
| Phonon | CP2K, starting model, and fitted model Γ-point frequencies in the same cell. The lower panel shows signed model errors. |
| Parallel MD | RMS displacement from each trajectory's own start and the sampled frames chosen for labeling. Optionally compare the minimum-image distance between two stable atom IDs. |
| Iterative MD | Starting error and the selected checkpoint's error after each interval on the same development set. Final independent scoring is recorded separately in the JSON report when available. |
| Multihead replay | Before and after force-component MAE and, when available, energy-difference MAE for each head against its own training labels. |

```sh
mlip-tune plot diagnostics --run parallel --atom-ids 1 2 --output figures/parallel
mlip-tune plot diagnostics --run iterative --output figures/iterative
mlip-tune plot diagnostics --run replay-run --execute --output figures/multihead
```

For a phonon run, first generate a CP2K package. Use `--branch` if the inventory has several phonon seeds.

```sh
mlip-tune plot phonon-reference --run phonon --output phonon-reference
while IFS= read -r case_id; do
  sh phonon-reference/run_case.sh "$case_id" "$PWD/phonon-results" cp2k.psmp
done < phonon-reference/case-list.txt
mlip-tune plot diagnostics --kind phonon --run phonon --reference phonon-reference \
  --results phonon-results --execute --output figures/phonon
```

The phonon reference requires `6N` Cartesian displacement single points. All three spectra use the same displacements and masses. The workflow symmetrizes the force constants and projects out the three rigid translations. A negative plotted wavenumber denotes an imaginary frequency. The CSV includes the squared mass-weighted mode overlaps used for matching. Individual mode identities within a degenerate subspace can depend on the eigenvector basis.
