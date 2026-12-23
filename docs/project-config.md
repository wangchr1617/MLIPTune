# Project TOML reference

Start with the [periodic example](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml). Paths
for model weights and inventories are relative to the project file unless a
setting explicitly takes a site asset path. Freeze the development and
independent splits before the first fit.

## Check a project before initialization

```sh
mlip-tune check --config project.toml
mlip-tune check --config project.toml --json
mlip-tune doctor --config project.toml
```

`check` reports configuration and input problems together. It checks TOML
syntax, required settings, unknown keys with close spelling suggestions, file
references, weights and reference asset digests, valence coverage, and split
overlap. It does not create a run directory or open externally sealed
independent labels. Check VASP paths on a host that can read the declared
POTCAR. When the TOML syntax itself prevents parsing, correct the reported
syntax error and check again.

For automation, the check command writes a JSON object with `passed` and
`issues`. The exit status is 0 for a passing check and 2 for reported issues.
`doctor` reports installed dependencies and available reference launchers.
Configuration checking and runtime inspection can be run in either order.

## Settings

| Setting | Common values |
| --- | --- |
| `recipe` | `periodic` for general periodic systems. Omit for the chloride interface recipe |
| `mode` | `real` or `replay` |
| `oracle` | `cp2k` (default) or `vasp` |
| `inventory`, `label_budget` | Data inventory path and maximum new labels in one round |
| `model.backend`, `model.device` | `matris` or `mace`, `cpu` or a CUDA device |
| `model.weights`, `model.sha256` | Pretrained checkpoint and digest |
| `sampling.strategy` | `trajectory_pool`, `parallel_md`, `iterative_md`, `phonon` or the recipe’s default |
| `sampling.total_label_budget` | Total unique new labels allowed in an adaptive campaign |
| `selection.strategy` | `pca_fps` or `committee` |
| `selection.top_k`, `selection.top_fraction` | Keep the highest-disagreement candidates before FPS |
| `selection.focus_elements`, `focus_radius_A` | Periodic committee target elements and optional minimum-image shell radius |
| `selection.min_force_std_eV_A` | Optional absolute committee force-disagreement floor |
| `training.profiles` | `readout`, `last_block`, `last_two_blocks`, `full` |
| `training.energy_weight`, `pair_weight`, `stress_weight` | Weights for the optional energy, pair and stress terms |
| `training.l2_reduction`, `l2_strength` | L2-SP reduction and coefficient. The default reduction is `mean` |
| `training.memory_mode` | `cpu_offload`, `gpu`, `checkpoint` |
| `training.loss_normalization` | `none` or `gates` |
| `training.loss_type`, `training.huber_delta` | `mse` or `huber`, positive threshold for Huber |
| `training.ensemble_seeds`, `training.ensemble_bootstrap` | Distinct member seeds and optional seeded resampling |
| `gates` | Physical acceptance thresholds and optional scales for the training objective |

See [sampling](sampling.md), [training](training-engine.md),
[reference protocols](reference.md) and [data preparation](prepare.md) for
complete examples and method-specific settings.

For external independent references, use [sealed evaluation import](prepare.md#register-independent-labels-outside-the-project).
