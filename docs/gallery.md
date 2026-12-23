# Tutorials

Start with the periodic silicon replay, or jump straight to a question about your data, forces, or potential export. Every tutorial is self-contained and runs offline on CPU after installation. Each page provides a downloadable notebook (`.ipynb`) and Python script (`.py`) that saves high-resolution PNG figures automatically.

```sh
python -m pip install mlip-tune matplotlib jupyter
```

If you only run the `.py` scripts, you can omit `jupyter`. All times below are rough laptop CPU runtimes once the packages are installed.

## Run a first project

### [Five minutes with an active learning replay](replay.md)

`CPU` `No weights` `Linux / macOS` · 10–30 s

Follow two synthetic Si frames from a proposed labeling budget to a comparison on an independent synthetic evaluation set.

- [Create a periodic Si project](replay.md#project)
- [Review the labeling budget](replay.md#plan)
- [Follow the selected frames](replay.md#selection)
- [Read the reports](replay.md#reports)

## Check the data and calculator

### [Keep related trajectories together](source_split.md)

`CPU` `No weights` · 5–15 s

Split 60 synthetic frames by source and see why two trajectories that share an initial structure must stay in the same split.

- [Trace the initial structures](source_split.md#sources)
- [Check both source identifiers](source_split.md#groups)
- [Color trajectories by assignment](source_split.md#plot)
- [What if every frame shares one batch?](source_split.md#batch)

### [Check ASE forces against energy changes](force_scan.md)

`CPU` `No weights` · 5–15 s

Move one atom through a synthetic Si lattice and compare the ASE force against the negative slope of the energy curve.

- [Displace atom 2](force_scan.md#scan)
- [Compare at the midpoint](force_scan.md#difference)
- [Overlay both estimates](force_scan.md#overlay)

## Check potential limits

### [When repulsion weakens under compression](si2.md)

`CPU` `Archived values` · 5–15 s

Reproduce the 66.3% drop in isolated Si₂ repulsion and compare it with universal ZBL and interval mean forces from public DMol97 energies.

- [Compare the endpoint forces](si2.md#endpoints)
- [Convert energy differences to mean forces](si2.md#mean)
- [Read the two panels](si2.md#compare)

### [Inspect a MACE export and compare two Si64 single points](export_check.md)

`CPU` `Mock export` `Archived errors` · 5–15 s

Dry-run the ML-IAP manifest contract, then plot two archived single-point comparisons to separate interface agreement from physical accuracy.

- [Describe the target runtime](export_check.md#export)
- [Read the manifest back](export_check.md#manifest)
- [Normalize the archived errors](export_check.md#errors)
- [What do small errors tell us?](export_check.md#limits)

For real weights, training, and LAMMPS execution, continue to [MACE fitting](mace.md) and the [joint tutorial with TDEkit](joint.md).
