# Project TOML reference

Start from the [periodic example](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml). Relative paths for model weights and inventories resolve against the directory containing `project.toml`, except where an option explicitly asks for a site asset path. Lock down your development and independent splits before running the first fit.

## Check a project before initialization

```sh
mlip-tune check --config project.toml
mlip-tune check --config project.toml --json
mlip-tune doctor --config project.toml
```

`check` validates the whole configuration in one pass: TOML syntax, required keys, unknown keys (with spelling suggestions), file paths, weight and asset digests, valence coverage, and split overlap. It creates no run directory and leaves externally sealed evaluation labels unread. (Check VASP paths on a host that can actually read the declared `POTCAR`.) If a syntax error blocks parsing, fix it first and rerun.

For scripting, `--json` prints an object containing `passed` and `issues`, exiting with `0` on pass and `2` on failure. `doctor` reports installed Python packages and available DFT launchers; you can run `check` and `doctor` in either order.

## Settings

| Setting | Common values or purpose |
| --- | --- |
| `recipe` | `periodic` for general periodic systems; omit for the chloride interface recipe |
| `mode` | `real` or `replay` |
| `oracle` | `cp2k` (default) or `vasp` |
| `inventory`, `label_budget` | Path to the data inventory and maximum new labels per round |
| `model.backend`, `model.device` | `matris` or `mace`; `cpu` or a CUDA device |
| `model.weights`, `model.sha256` | Pretrained checkpoint path and SHA-256 digest |
| `sampling.strategy` | `trajectory_pool`, `parallel_md`, `iterative_md`, `phonon`, or the recipe default |
| `sampling.total_label_budget` | Total unique new labels allowed across an adaptive campaign |
| `selection.strategy` | `pca_fps` or `committee` |
| `selection.top_k`, `selection.top_fraction` | Keep the highest-disagreement candidates before running FPS |
| `selection.focus_elements`, `focus_radius_A` | Target elements and optional minimum-image shell radius for periodic committees |
| `selection.min_force_std_eV_A` | Optional absolute committee force-disagreement floor |
| `training.profiles` | `readout`, `last_block`, `last_two_blocks`, `full` |
| `training.energy_weight`, `pair_weight`, `stress_weight` | Weights for optional energy, energy-pair, and stress losses |
| `training.l2_reduction`, `l2_strength` | L2-SP reduction (`mean` by default, or `sum`) and coefficient |
| `training.memory_mode` | `cpu_offload`, `gpu`, or `checkpoint` |
| `training.loss_normalization` | `none` or `gates` |
| `training.loss_type`, `training.huber_delta` | `mse` or `huber` (with positive `huber_delta`) |
| `training.ensemble_seeds`, `training.ensemble_bootstrap` | Per-member random seeds and optional seeded resampling |
| `gates` | Acceptance thresholds (also usable as loss-normalization scales) |

See [sampling](sampling.md), [training options](training-engine.md), [reference protocols](reference.md), and [data preparation](prepare.md) for full examples and method-specific keys. If independent reference labels live outside the project directory, see [sealed evaluation import](prepare.md#register-independent-labels-outside-the-project).
