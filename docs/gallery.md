# Tutorials

Start with a periodic Si project or jump straight to a question about your data or potential. Each tutorial includes a downloadable notebook and Python script. Install `mlip-tune` first, then run the cells in order, offline. The times below allow for reading the output and assume a working Python environment.

## Run a first project

### [Five minutes with an active learning replay](replay.md)

`CPU` `No weights` `Linux / macOS` · 5 min

Follow two synthetic Si frames from a proposed labeling budget to a comparison on independent data.

[Project](replay.md#project) · [Budget](replay.md#plan) · [Selected frames](replay.md#selection) · [Reports](replay.md#reports)

## Check the data and calculator

### [Keep related trajectories together](source_split.md)

`CPU` `No weights` · 3 min

Split 60 frames by source and see why two trajectories that start from the same structure must stay together.

[Sources](source_split.md#sources) · [Group assignments](source_split.md#groups) · [Plot the split](source_split.md#plot) · [One shared batch](source_split.md#batch)

### [Check ASE forces against energy changes](force_scan.md)

`CPU` `No weights` · 3 min

Move one atom through a synthetic Si lattice and compare the ASE force with the negative slope of the energy curve.

[Displacements](force_scan.md#scan) · [Finite differences](force_scan.md#difference) · [Overlay the curves](force_scan.md#overlay)

## Decide what a model can do

### [When repulsion weakens under compression](si2.md)

`CPU` `Archived values` · 4 min

Compare the 66.3% drop in Si₂ repulsion with universal ZBL and interval averages from public DMol97 energies.

[Endpoint forces](si2.md#endpoints) · [Mean force](si2.md#mean) · [Interpret both panels](si2.md#compare)

### [Inspect a MACE export and compare two Si64 single points](export_check.md)

`CPU` `Mock export` `Archived errors` · 5 min

Inspect an ML-IAP manifest, then use two archived comparisons to distinguish interface agreement from physical accuracy.

[Runtime](export_check.md#export) · [Manifest](export_check.md#manifest) · [Normalize errors](export_check.md#errors) · [Interpret the limits](export_check.md#limits)

For the steps that require actual weights and LAMMPS, continue to [MACE fitting](mace.md) and the [joint tutorial with TDEkit](joint.md).
