# Scientific recipes

The project TOML selects a built-in recipe with `recipe = "periodic"`. The run copies this choice into its frozen inputs. The field `recipe` on an inventory row still identifies the material or composition group used within that recipe.

The `periodic` recipe supports crystal and slab geometries with explicit CP2K element settings. It provides phonon and MD sampling, ranks candidates within each branch, and can score energy differences between ordered frames in the same branch. The phonon sampler requires an XYZ-periodic simulation cell. Omitting `recipe` selects the chloride interface protocol. It provides PLUMED reaction windows, reaction-state checks, and site-specific scores.

The common `Run` class handles input integrity, splits, job handoff, label collection, training, and independent validation. The CP2K backend builds and verifies single-point inputs for declared XY or XYZ boundaries. A recipe supplies its physical defaults and chooses a supported reference protocol.

To add a scientific recipe, register a module in [`recipes/__init__.py`](https://github.com/wangchr1617/MLIPTune/blob/main/src/matris_workflow/recipes/__init__.py). The chloride interface module is the example. A recipe defines:

- `name`, `min_label_budget`, and `require_pairs`
- `propose`, `sample_windows`, and `select` for planning, sampling, and choosing label targets
- `reference_protocol` and `reference_input` for the DFT protocol and deck
- `check_state`, `segments`, and `force_observables` for scoring and paired energies
- Optional `make_demo` and `archived_dataset` for examples and archive plots

Use `network` and `trajectory_group` to track families of related geometries in the inventory. The common split checks keep those groups separate. Keep user-facing stage names and job reports consistent across recipes. Add checks against compatible real reference data before documenting a new recipe as validated.
