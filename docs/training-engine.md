# Training options

Both MatRIS and MACE build each training graph once per fit and cache it in memory, creating fresh tensors on every forward pass for force and stress derivatives. If host RAM is tight, set `graph_cache = false` to rebuild graphs on demand instead:

```toml
[training]
profiles = ["last_block"]
epochs = 4
lr = 5e-6
batch_size = 4
lr_schedule = "cosine"
weight_decay = 1e-6
energy_weight = 0.1
energy_alignment = "mean"
pair_weight = 0.1
```

## Batch size and learning rate

- `batch_size` (alias `grad_accum_steps`) sets how many frames are averaged before each Adam update. Evaluating one frame at a time keeps memory modest and handles varying atom counts naturally.
- Frame losses run first, followed by energy-pair losses in separate batches; the final batch in each group averages over its actual size.
- `lr_schedule` defaults to `constant`. Selecting `cosine` decays the learning rate from `lr` toward zero over the planned Adam updates.
- `weight_decay` controls Adam's weight decay. Defaults are `batch_size = 1`, `lr_schedule = "constant"`, and `weight_decay = 0`.

Run `mlip-tune training-plan` to preview the exact update count and example ordering. After fitting, the training report separates mean squared losses for frames and pairs.

## Joint energy and force loss

By default, MLIPTune fits forces and any supplied relative energy pairs. Set a positive `energy_weight` to fit energy per atom on individually labeled frames as well, or set `pair_weight = 0` to turn off pair loss. The energy offset stays fixed throughout the fit, so each target equals the reference energy plus that offset in the checkpoint's convention.

- `energy_alignment = "mean"` sets one constant offset equal to the mean per-atom difference between initial predictions and reference energies over the training frames.
- `energy_alignment = "e0"` fits one offset (eV/atom) per element from initial predictions and training labels. The report logs both the fitted offsets and the numerical rank; if rank is lower than the element count, the training compositions cannot separate every element uniquely, so supply explicit offsets instead.
- With `energy_alignment = "e0"`, you can pass `energy_e0 = { Si = 75.0 }` directly for every element appearing in training. (The number shown only illustrates the syntax; choose values matching your own reference and checkpoint.)

In multihead replay, offsets are fitted separately per head; keep reference methods and energy conventions consistent within each head. The checkpoint always retains its native energy convention at inference time.

## MatRIS and MACE stress loss {#matris-stress-loss}

For three-dimensional periodic cells, enable analytical stress in CP2K and set a positive `stress_weight`:

```toml
[cp2k]
stress = true

[training]
energy_weight = 0.1
energy_alignment = "mean"
stress_weight = 50.0
pair_weight = 0.0

[gates]
stress_eV_A3 = 0.01
```

The stress term averages the squared error across all six ASE Voigt components (`xx yy zz yz xz xy`, in eV/Å³, tensile-positive) and multiplies by `stress_weight`. Every frame in a stress fit must carry a stress label produced by the same reference protocol. The default `stress_weight` is zero.

Both MatRIS and MACE report `supports_stress`. Set `model.task = "efs"` to request stress explicitly (the importer sets this automatically when it sees stress labels or NPT). MACE preserves differentiable stress tensors across gradient accumulation using fresh graph tensors on every pass. Synthetic replay does not support stress. See [Run handoffs](run-handoffs.md) for a periodic VASP stress example and [isotropic NPT](sampling.md#isotropic-npt-sampling) for restart conditions.

To verify the real MatRIS path locally, set `MLIPTUNE_MATRIS_WEIGHT` to a local checkpoint and run `python -m unittest discover -s tests -p test_training_stress.py`.

## Verify cache parity

With a local model and its backend installed, this test confirms that energies, forces, and trainable parameter gradients agree with graph caching enabled and disabled, and reports conversion counts:

```sh
MLIPTUNE_MATRIS_WEIGHT=/path/to/model.pth.tar \
MLIPTUNE_MACE_WEIGHT=/path/to/model.model MLIPTUNE_MACE_HEAD=default \
python -m unittest discover -s tests -p test_training_cache_backends.py
```

Set only the environment variable(s) for the backend(s) you want to test.

## CUDA memory and timing

Choose how PyTorch handles saved autograd tensors via `training.memory_mode`:

| Policy | Behavior |
| --- | --- |
| `cpu_offload` | Default. Moves saved tensors to pinned host RAM on CUDA; reserve sufficient host memory in your batch job. |
| `gpu` | Keeps saved tensors on the GPU. Best when your largest frame fits comfortably in VRAM. |
| `checkpoint` | Enables activation recomputation on MatRIS (unsupported ops raise an error). |

`train/report.json` saves `epoch_history` for the winning fit alongside full histories for every profile and committee member, recording sampled RSS, CUDA allocated/reserved peaks, training wall time (excluding checkpoint writes), and mean time per optimizer update. Compare steady-state performance using later epochs, and run each mode in a fresh process for clean host-memory baselines.

## Balance loss terms

The default `loss_normalization = "none"` and `loss_type = "mse"` compute standard weighted MSE. To normalize every residual relative to a physical target, set `loss_normalization = "gates"` and supply positive scales in `[gates]` (`force_eV_A`, `energy_eV_per_atom`, `stress_eV_A3`, and `pair_eV`). Energy uses per-atom residuals, and pair loss stays on its separate schedule.

Set `loss_type = "huber"` with a positive `huber_delta` for quadratic behavior near zero and linear behavior in the tails. With gate normalization, `huber_delta` is measured in multiples of the gate; otherwise it uses raw input units.

`training-plan` summarizes the chosen objective, weights, and scales, and each epoch logs the weighted loss terms and their fraction of the frame objective (inactive terms contribute zero).

## L2-SP with mixed-composition replay

```toml
[training]
strategy = "l2_sp"
l2_reduction = "sum"
l2_strength = 0.25
pair_weight = 1.0
loss_normalization = "gates"
```

Let N be the number of trainable scalar parameters. Default `l2_reduction = "mean"` multiplies the sum of squared displacements from the starting checkpoint by `l2_strength / N`, whereas `"sum"` multiplies by `l2_strength` directly (divide the mean-mode strength by N to get the equivalent sum-mode value for the same profile).

Reports track parameter RMS displacement per epoch and on the selected checkpoint. If an active L2-SP term accounts for less than 0.0001 of a nonzero total weighted loss, `warnings` flags `l2_sp_contribution_negligible`. Inspect weighted fractions, parameter RMS, and held-out energy errors together, and retune `pair_weight` or `l2_strength` whenever you change the trainable profile.
