# Periodic MD sampling and selection

Both `parallel_md` and `iterative_md` run fixed-cell molecular dynamics. Velocity Verlet NVE is the default; switch to Langevin NVT when you need temperature control during sampling:

```toml
[sampling]
strategy = "iterative_md"
rounds = 2
steps = 100
sample_every = 5
timestep_fs = 1.0
ensemble = "nvt"
temperature_K = 300.0
friction_fs_inv = 0.01
min_distance_A = 0.65
max_force_eV_A = 50.0
max_energy_change_eV_per_atom = 10.0
```

Assign a `velocity_seed` to each MD branch so branches with the same seed and model reproduce identical Langevin noise. In iterative MD, each round resumes from the saved positions, momenta, and RNG state while updating the forces with the newly fitted potential.

## Safety checks

Before every potential evaluation, MLIPTune checks the proposed geometry against `min_distance_A`. It then verifies that energies and forces are finite, that the maximum atomic force stays below `max_force_eV_A`, and that the energy per atom has not drifted too far from the start of the current interval under the same potential. Tune these limits for your material and temperature.

If a trajectory stops early, MLIPTune keeps all previously sampled safe frames plus the last safe step after the starting frame (even when it falls between sampling strides), while leaving the failing configuration out of the candidate pool. Check `trajectories.<branch>.termination` in `sample/report.json` for the stop reason, attempted step, and last safe step. If the starting structure itself fails these checks, no restart state is saved.

## PCA and farthest-point sampling

Periodic selection describes each structure using its elemental fractions and a smooth histogram of neighbor distances (within 6 Å, normalized per atom) for every unordered element pair. This descriptor is invariant to translation, global rotation, atom reordering, and periodic wrapping, though distinct arrangements with identical pair-distance distributions can share a descriptor.

Within each branch, MLIPTune standardizes these descriptors, projects them with PCA, and ranks eligible frames by farthest-point sampling (FPS). `select/report.json` records the descriptor settings. When a committee is active, the force-disagreement threshold decides which frames are eligible; otherwise, DFT residual feedback can also prioritize frames close to high-error development structures.

## Isotropic NPT sampling

With a stress-capable MatRIS or MACE checkpoint and an unconstrained 3D periodic cell, you can sample variable volumes using the isotropic Martyna–Tobias–Klein (MTK) barostat driven by ASE stress. The cell shape stays fixed while its overall scale fluctuates.

Add these settings to a periodic project that already has a checkpoint, reference protocol, and splits:

```toml
[sampling]
strategy = "iterative_md"
ensemble = "npt"
rounds = 2
total_label_budget = 8
workers = 1
steps = 12
sample_every = 3
timestep_fs = 1.0
temperature_K = 300.0
pressure_GPa = 0.0
thermostat_damping_fs = 100.0
barostat_damping_fs = 1000.0
max_abs_pressure_GPa = 50.0
min_volume_ratio = 0.7
max_volume_ratio = 1.4
```

Give each inventory branch its own `velocity_seed`; individual branches can also override `temperature_K`, `steps`, and `sample_every`. To start from different volumes or strains, provide separate seed structures. Iterative sampling defaults to one worker, and you can raise `workers` to run branches in parallel when memory allows.

Each branch report logs the time, temperature, volume, and total pressure (including kinetic terms) at every safe step, plus the first failed step and stop reason if terminated. Volume bounds always refer to the branch's initial cell across rounds, and `max_abs_pressure_GPa` caps the magnitude of the instantaneous pressure regardless of target pressure.

Restarts restore the cell, positions, momenta, MTK thermostat/barostat state, and RNG state from the last safe step. Keep the time step, target temperature and pressure, and damping times unchanged on restart, and match ASE versions when comparing trajectories.

## Committee selection with a limited pool

Under `[selection]`, set either `top_k` or `top_fraction` (mutually exclusive) to keep only the highest-disagreement candidates before running FPS. You can add `min_force_std_eV_A` as a hard floor, though selection will stop if every candidate falls below it.

Under `[training]`, enable `ensemble_bootstrap = true` alongside `ensemble_seeds` to resample eligible training data with replacement per committee member. Sample counts are reproducible for a fixed seed and pool, and receipts track which samples each member saw across rounds.

### Focus the periodic committee on a local environment

```toml
[selection]
strategy = "committee"
top_fraction = 0.5
focus_elements = ["Zr"]
focus_radius_A = 3.4
```

Use `focus_elements` to restrict committee scoring to specific species; adding `focus_radius_A` includes neighboring atoms within that minimum-image cutoff around any target atom. A candidate lacking the target elements raises an error. Before any committee members have been trained, round one falls back to ordinary PCA/FPS.

When focused scoring is active, it drives both the disagreement floor and pre-FPS ranking. In `select/report.json`, check `committee_scores_eV_A` (focused score), `global_committee_scores_eV_A` (whole-frame max), `committee_focus_atom_counts`, and `committee_ranking_comparison` (rank overlap and median scores).
