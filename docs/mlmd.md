# Molecular dynamics

Run a short synthetic Lennard-Jones example from the source checkout. The example checks restart and file handling. Its MSD has insufficient sampling.

```sh
mlip-tune doctor --config examples/mlmd/protocol.json
mlip-tune mlmd --check --config examples/mlmd/protocol.json
mlip-tune mlmd --config examples/mlmd/protocol.json --output demo --max-steps 5
mlip-tune mlmd --config examples/mlmd/protocol.json --output demo --resume
```

## Approved checkpoints

Use a separate environment for each backend. A real run requires a compute-side model digest or read-only model root and an independent `--qualification FILE`. The JSON below illustrates the input format. Select durations and time steps for the system.

```json
{
  "structure": "cell.extxyz",
  "model": {"backend": "sevennet", "weights": "sevennet.pth", "device": "cuda", "task": "efs"},
  "temperatures_K": [300, 450, 600],
  "seeds": [13, 87],
  "equilibration_steps": 20000,
  "production_steps": 100000,
  "timestep_fs": 0.5,
  "sample_every": 10,
  "analysis": {"species": "Li", "discard_fs": 2000, "ballistic_fs": 500}
}
```

The qualification binds `backend`, `model_sha256`, `interface` (ase), `engine` (mliptune_mlmd), `elements`, `properties` (energy, forces and optionally stress), `ensembles` and the selected head or modality. Supply validated ranges as [low, high] in `temperature_K` and `pressure_GPa`. Use `temperature_by_ensemble_K` to supply distinct ranges keyed by ensemble (e.g. `{"npt":[300,300],"nvt":[300,900]}`). Each requested stage is checked against its own range. Out-of-range requests carry a warning. Only an efs checkpoint with independent stress and NPT checks can equilibrate the density.

Use `MLIPTUNE_TRUSTED_MODEL_SHA256` for one weight file. For several approved files, supply a path-to-digest mapping through `TrustPolicy(artifacts=...).activate()`. Each additional `committee` entry follows the primary model schema. The maximum vector standard deviation of forces flags extrapolation above `disagreement_eV_A` (default 0.25 eV/Å). Review flagged structures in `extrapolation.extxyz`. This diagnostic measures model spread.

## Protocol and output

The default sequence uses FIRE, isotropic MTK NPT, then Langevin NVT in the final equilibrium cell. For another sequence, replace the two step counts with `"stages": [{"ensemble":"nve","steps":2000}]` or a list of stages. The last interval supplies production frames. The default NVE drift stop is 0.01 eV/atom/ps with a 1 ps normalization floor. Each checkpoint includes the full-precision coordinates, momenta, active random generator, barostat, thermostat and energy reference. Keep the same model bytes, protocol, environment and input to resume.

`trajectory.extxyz` includes 1-based atom IDs, periodic cells, wrapped positions and `unwrapped_A`. Unwrapping sums minimum displacements at integration frequency in the destination cell. Use the wrapped geometry for pair distances. Split the file by branch, stage and role before analysis. `thermo.csv` records the same sample times. The manifest pins those files, the summary, checkpoint and receipt.

## Tracer diffusion

Both the equilibration and production stages must pass temperature and volume checks. Default NPT requires at least 3000 steps (three barostat time constants). For single-stage NVE or NVT, set `analysis.discard_fs` to reserve the warmup. The excluded interval must span at least 100 steps and three thermostat times (300 fs for the default thermostat or NVE). Each of its final two quarters must contain at least eight sampled temperatures with an average within 15% of the target. A short or unstable interval withholds the diffusion estimate.

The estimator fits the multi-origin 3D MSD of production frames relative to the mass centre. It excludes at least three lags, 1% of the interval and the requested ballistic window. Default fit ends at 5% of the interval. Fewer than 128 frames or nine fit lags, dominant drift, non-diffusive scaling or inconsistent slopes withhold D. An estimate reports the largest of the block standard error, the difference from the block mean and the variation across three windows.

Stable status also requires confirmed equilibration, at least eight effective nonoverlapping segments, five blocks, a log slope of 0.85 to 1.15, R² ≥ 0.98, at least 1 Å² MSD and ≤25% relative uncertainty. Independent seeds are pooled by equal weight. The thresholds are sampling diagnostics. Temperatures stay separate and no room-temperature value is extrapolated.

[ASE MD](https://docs.ase-lib.org/ase/md.html) · [NPT unwrapping](https://doi.org/10.1021/acs.jctc.3c00308) · [Diffusion statistics](https://arxiv.org/abs/2003.09193)
