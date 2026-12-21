# Training options

MatRIS and MACE build each training graph once per fit and keep it in memory.
Every forward pass gets fresh tensors for force and stress derivatives. Set
`graph_cache = false` to reduce memory use by rebuilding graphs when needed.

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

- `batch_size` averages gradients over this many frames before each Adam
  update. `grad_accum_steps` is an alias. Each frame is evaluated separately
  to limit memory use and support different atom counts.
- Frame losses and pair losses use separate batches in that order. The last
  batch in each group uses its actual size to average gradients.
- The default schedule is `constant`. With `cosine`, the learning rate starts
  at `lr` and decays towards zero over the planned Adam updates.
- `weight_decay` sets Adam's weight decay. The defaults are one example per
  update, a constant learning rate, and zero weight decay.

`training-plan` reports the number of optimizer updates and the example order.
The training report records separate mean squared losses for frames and pairs.

## Joint energy and force loss

The default loss uses forces and any supplied relative energy pairs. Set a
positive `energy_weight` to also fit energy per atom on each individually
labeled frame. Set `pair_weight = 0` to omit the pair loss. The chosen energy
offset is fixed for the fit. The label energy plus this offset is the target
in the checkpoint's energy convention.

- `energy_alignment = "mean"` uses the mean per-atom difference between input
  checkpoint predictions and reference energies over the training frames.
- `energy_alignment = "e0"` uses one offset in eV per atom for each element. It
  fits these offsets from the input checkpoint predictions and training labels.
  The report gives the fitted offsets and the numerical rank of the fit.
  A rank smaller than the number of elements means the training compositions
  constrain combinations of offsets. Supply explicit offsets when each
  element's value needs to be determined independently.
- With `energy_alignment = "e0"`, set `energy_e0 = { Si = 75.0 }` to supply
  offsets directly. Include each element that appears in the training frames.
  The example value shows the syntax. Choose values for your reference and
  checkpoint.

For multihead replay, offsets are fitted per output head. Keep the reference
method and energy convention consistent within each head. The final report
records the offsets and the energy loss for each epoch. The checkpoint
keeps the model's native energy convention for inference.

## MatRIS and MACE stress loss {#matris-stress-loss}

For a three-dimensional periodic cell, enable analytical stress in the CP2K
reference and set a positive stress weight.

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

The loss fits all six ASE Voigt components in `xx yy zz yz xz xy` order in
eV/Å³. Tensile stress is positive. The stress term is the configured weight
times the mean squared error across these six components. Its weighted
value is recorded for each training epoch. All frames in a stress fit need
stress labels under the same reference protocol. The default stress weight
is zero.

MatRIS and MACE both implement `supports_stress`. Set `model.task = "efs"` for explicit
stress requests. The importer selects this task for stress labels or NPT. MACE retains
the differentiable stress tensor during training. Each pass uses fresh graph tensors,
including during gradient accumulation. Synthetic replay rejects stress. See the
[periodic VASP example](run-handoffs.md) for sealed evaluation and [NPT](sampling.md#isotropic-npt-sampling)
for the restart requirements.

To check the real MatRIS path in a configured runtime, set a trusted
`MLIPTUNE_MATRIS_WEIGHT` and run
`python -m unittest discover -s tests -p test_training_stress.py`.

## Verify cache parity

Use a trusted local model and its backend runtime. The tests compare energy,
forces, and trainable parameter gradients over repeated forward passes. They
also count graph conversions with and without the cache.

```sh
MLIPTUNE_MATRIS_WEIGHT=/path/to/model.pth.tar \
MLIPTUNE_MACE_WEIGHT=/path/to/model.model MLIPTUNE_MACE_HEAD=default \
python -m unittest discover -s tests -p test_training_cache_backends.py
```

Set the checkpoint variable for each backend you want to test.

## CUDA memory and timing

Set `training.memory_mode` to one of the following policies.

| Policy | What it does |
| --- | --- |
| `cpu_offload` | Default. Moves saved autograd tensors to pinned host memory on CUDA. Allow enough host RAM in the batch allocation. |
| `gpu` | Keeps saved tensors on the CUDA device. Use when the largest training frame fits in device memory. |
| `checkpoint` | Enables activation recomputation for MatRIS. The backend reports unsupported checkpoint operations as errors. |

`train/report.json` includes the selected fit's `epoch_history` as well as
the full profile and committee histories. Each epoch records sampled process
RSS, CUDA allocated and reserved peaks when applicable, training time
without checkpoint writes, and mean time per optimizer update. Use a later
epoch for steady-state comparisons. Run each mode in a fresh process for a
comparable host memory baseline.

## Balance loss terms

The default `loss_normalization = "none"` and `loss_type = "mse"` preserve
the existing weighted MSE. To express each residual relative to a physical
target, use `loss_normalization = "gates"`. Give each enabled term a positive
scale in `[gates]`. The keys are `force_eV_A`, `energy_eV_per_atom`,
`stress_eV_A3` and `pair_eV`. The energy loss uses residuals per atom.
Pair loss retains its separate update schedule.

Set `loss_type = "huber"` and a positive `huber_delta` for a quadratic region
near zero and a linear tail. With gate normalization the delta is in
multiples of the gate. With raw residuals it uses each term's input units.

`training-plan` reports the selected objective, weights, and scales.
Each fitted epoch reports the resulting weighted loss components and
their fractions in the frame objective. An inactive term contributes zero
to that objective.

## L2-SP with mixed-composition replay

```toml
[training]
strategy = "l2_sp"
l2_reduction = "sum"
l2_strength = 0.25
pair_weight = 1.0
loss_normalization = "gates"
```

Let N be the number of trainable scalar parameters. The default
`l2_reduction = "mean"` multiplies the sum of squared displacements from
the starting checkpoint by `l2_strength / N`. With `"sum"`, the multiplier
is `l2_strength`. Divide the mean-mode strength by N for an equivalent
sum-mode coefficient on the same training profile.

The report records the RMS displacement of those parameters per epoch and
for the selected checkpoint. `warnings` includes
`l2_sp_contribution_negligible` for an active L2-SP term below 0.0001 of
total weighted loss in an epoch with nonzero total loss. Inspect weighted
fractions, parameter RMS, and held-out energy errors together. Use
`pair_weight` to balance force and same-composition energy differences
against the development and fixed regression sets. Recheck both fractions
after changing the trainable profile or `l2_strength`. The values above are
a starting point for calibration on the open sets.
