# Scientific recipes

In your project TOML, set `recipe = "periodic"` to select the general periodic recipe; MLIPTune copies this choice into the run's frozen inputs. (Note that the separate `recipe` field on each inventory row names the material or composition group inside that workflow.)

The `periodic` recipe handles crystal and slab geometries with explicit per-element CP2K settings. It supports phonon and MD sampling, ranks candidates inside each branch, and can score energy differences between ordered frames from the same branch. Phonon sampling requires a cell that is periodic in all three directions (XYZ). If you omit `recipe` altogether, MLIPTune selects the default chloride interface protocol, which provides PLUMED reaction windows, reaction-state checks, and site-specific metrics.

Underneath every recipe, the shared `Run` class handles input checks, data splitting, job handoffs, label collection, training, and independent validation. The CP2K backend generates and checks single-point decks for declared XY or XYZ boundaries, while each recipe supplies physical defaults and selects a compatible reference protocol.

To add a new recipe, follow the chloride interface module and register your implementation in [`recipes/__init__.py`](https://github.com/wangchr1617/MLIPTune/blob/main/src/matris_workflow/recipes/__init__.py). Each recipe defines:

- `name`, `min_label_budget`, and `require_pairs` to specify its name, minimum labeling budget, and pair-energy requirement
- `propose`, `sample_windows`, and `select` for planning, sampling, and selecting frames to label
- `reference_protocol` and `reference_input` for the DFT protocol and generated input deck
- `check_state`, `segments`, and `force_observables` for scoring and paired energy differences
- Optional `make_demo` and `archived_dataset` hooks for synthetic examples and plots

Use `network` and `trajectory_group` in the inventory to group related geometries; the shared split checker keeps each group inside a single split. Keep stage names and report layouts consistent across recipes, and verify any new recipe against compatible real reference data before treating it as validated.
