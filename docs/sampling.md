# Periodic MD sampling and selection

Both `parallel_md` and `iterative_md` use fixed-cell dynamics. Velocity Verlet NVE remains the default. Select Langevin NVT when the sampling interval needs temperature control.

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

Set a `velocity_seed` on each MD branch. Branches started with the same seed and model reproduce their Langevin noise. Iterative MD resumes from the saved positions, momenta, and random-number generator state. Fitting a new potential changes the forces in the next interval.

## Safety checks

Each step checks the proposed geometry and applies the minimum-distance limit before calling the potential. Forces and potential energy must be finite. The largest atomic force must stay within `max_force_eV_A`. The energy check compares the potential energy per atom with the first configuration of the current interval under the same potential. Tune these limits to the system and conditions.

A stopped trajectory retains the previously sampled safe frames and its last safe step after the starting configuration, including a terminal frame between sampling strides. The failing configuration stays out of the candidate pool. See `trajectories.<branch>.termination` in `sample/report.json` for the reason, attempted step, and last safe step. The restart state is absent if the starting configuration itself fails its safety checks.

## PCA and farthest-point sampling

Periodic selection summarizes each candidate using elemental fractions and a smooth histogram of neighboring distances for each unordered element pair. The descriptor includes periodic images within 6 Å and scales neighbor counts per atom. Translating or rotating the structure and cell, reordering atoms, and wrapping atoms into equivalent periodic images leave the features unchanged. The descriptor responds to structural changes that alter the radial distributions. Arrangements with identical pair distributions can share a descriptor.

The workflow standardizes these features within each branch, projects them with PCA, and ranks eligible frames by farthest-point sampling. The selection report identifies the descriptor and its settings. When a committee score is configured, the force-disagreement threshold controls eligibility. The prior DFT residual feedback remains available for ranking by proximity to a development frame.

## Isotropic NPT sampling

Use a stress-capable MatRIS or MACE checkpoint and an unconstrained three-dimensional periodic structure. NPT uses the potential's ASE stress to drive the isotropic Martyna–Tobias–Klein barostat. The cell shape stays fixed while its scale can change.

Add this to a periodic project that already has a checkpoint, reference protocol, and data splits.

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

Set a distinct `velocity_seed` for each inventory branch. A branch can override `temperature_K`, `steps`, and `sample_every`. Use different seed structures to start at different volumes or strains. Iterative sampling uses one worker by default. Increase `workers` to run branches concurrently when you have enough memory.

The per-branch trajectory report records every safe step with its time, temperature, volume, and total pressure, including the kinetic contribution. The report also records the first failed step, the reason, and the last safe frame. Volume limits use the branch's original cell across rounds. The pressure limit uses the magnitude of the instantaneous pressure, independent of the pressure set point.

Resume with the cell, positions, momenta, MTK thermostat and barostat variables, and the random generator state from that branch's final safe step. Keep the time step, target temperature and pressure, and thermostat and barostat damping times fixed on restart. Match the ASE version when comparing restart trajectories.

## Committee selection with a limited pool

Set `top_k` or `top_fraction` under `[selection]` to rank new candidates by
committee force disagreement before farthest-point sampling. The two
settings are mutually exclusive. Add `min_force_std_eV_A` if you also need
a hard floor. An explicitly chosen floor can still stop selection if every
candidate falls below it.

Set `ensemble_bootstrap = true` under `[training]` alongside
`ensemble_seeds` to resample eligible training data with replacement for
each member. For a fixed seed and training pool the counts are reproducible.
The training and continuation receipts preserve each member's sample
identity across rounds.

### Focus the periodic committee on a local environment

```toml
[selection]
strategy = "committee"
top_fraction = 0.5
focus_elements = ["Zr"]
focus_radius_A = 3.4
```

Set `focus_elements` to score atoms of those elements. Add
`focus_radius_A` to include all atoms within that distance of any target
atom under the minimum-image convention. A candidate without the target
elements raises an error. An iterative campaign with no fitted members yet
starts with its ordinary PCA/FPS bootstrap.

The focused score controls the disagreement floor and the relative ranking
before FPS. `select/report.json` stores the ranking score in
`committee_scores_eV_A`, the whole-frame maximum in
`global_committee_scores_eV_A`, the atom count in
`committee_focus_atom_counts`, and raw rank overlap and local selected and
unselected medians in `committee_ranking_comparison`.
