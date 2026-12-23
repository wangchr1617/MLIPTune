# From MACE fine-tuning to radiation damage simulations

[Read this tutorial in TDEkit](https://wangchr1617.github.io/TDEkit/joint/) · [Si₂ repulsion](https://wangchr1617.github.io/MLIPTune/si2/) · [Si64 interface comparison](https://wangchr1617.github.io/MLIPTune/export_check/)

MLIPTune and TDEkit live in separate Python environments and share no runtime code. The only thing that crosses the boundary is the exported potential file together with its `export_manifest.json`. Before starting, see [MACE fitting](https://wangchr1617.github.io/MLIPTune/mace/) and [recoil job inputs](https://wangchr1617.github.io/TDEkit/tde-job/).

## Choose a checkpoint

Install MLIPTune with the `mace` extra, group related trajectories before splitting, and fit a `readout` baseline on periodic Si under a single DFT protocol. Compare energy per atom, force vectors, and (for an `efs` model) tensile-positive stress on your development set before approving independent evaluation. Record the chosen checkpoint digest and head name, and keep evaluation labels outside the training environment.

Next, screen every element pair with `scan_dimers`, comparing the outward radial force against both the negative numerical derivative of the energy and an independent short-range reference. In the Si example recorded below, short-range repulsion drops on compression, so high-energy collision runs stop right here; the remaining steps show a low-energy interface check only.

## Transfer the potential

Point `CANDIDATE` to a single-head checkpoint whose SHA-256 digest is pinned separately, and export to a fresh directory from an environment that has `cuEquivariance` installed:

```sh
python -m mlip_tune export-lammps --model "$CANDIDATE" --output inputs/model \
  --interface mliap --accelerator kokkos --dtype float64 --json
```

In a separate TDEkit environment (with the `analysis` extra), start from a complete Si `single_recoil` job saved as `inputs/single.json`, with its structure, reference lattice, and thermal state files placed under `inputs/`. Set `LMP` to a verified ML-IAP/Kokkos executable, and set `ARTIFACT_SHA256` to the independently checked digest of the **exported** file (not the native checkpoint digest):

```python
import json
import os
from pathlib import Path
from tdekit import standalone_mace, inspect_job

root = Path("inputs")
job = json.loads((root / "single.json").read_text())
job.update(standalone_mace(
    root, "model/export_manifest.json", elements=["Si"],
    artifact_sha256=os.environ["ARTIFACT_SHA256"],
    executable=os.environ["LMP"], gpus=1,
))
path = root / "mace.json"
with path.open("x") as stream:
    json.dump(job, stream)
print(inspect_job(path, standalone=True))
```

Calling `inspect_job` checks files and hashes without launching LAMMPS. Verify atom-type order, units, and atom IDs on static structures first. For an authorized low-energy run, point the standalone CLI at the same config with a fresh work directory and `--trust-model-sha256` set to the artifact digest, then inspect the engine log to confirm GPU execution.

## Return candidates

To feed interesting recoil frames back into active learning, select them from a completed search record with `export_feedback`, keeping the thermal seed, frame index, and selection reason. Hand `feedback.json` and `candidates.extxyz` to `quarantine_feedback` along with digests of any protected datasets (such as the held-out test set). Review duplicates and provenance before approving any new DFT labels, and keep verification frames isolated.

## Recorded checks

**Software tested:** Both libraries install and run independently. Job inspection and candidate quarantine need no shared Python process.

**Interface verified:** Archived release-candidate checks compare native MACE against LAMMPS ML-IAP/Kokkos (`float64`) on ideal diamond Si at 5.43 Å (A) and a small perturbation (B), matching forces by atom ID and converting pressure to tensile-positive ASE stress:

| Si64 | ΔE (eV/atom) | max ‖ΔF‖ (eV/Å) | max abs(Δσ) (eV/Å³) |
| --- | ---: | ---: | ---: |
| A | 3.553 × 10⁻¹⁵ | 1.0275 × 10⁻¹⁴ | 8.736 × 10⁻¹⁰ |
| B | 8.882 × 10⁻¹⁶ | 1.9725 × 10⁻¹⁴ | 9.788 × 10⁻¹⁰ |

**Engine validated:** LAMMPS with Kokkos 5.2.1 ran on one RTX 5090 GPU for a Si64 `[110]` 1 eV impulse (eight 0.125 fs steps, nine frames over 1 fs). A separate CPU run with Si SW used the same energy, direction, and duration. Neither 1 fs run tests defect persistence.

**Physically validated:** No. When isolated Si₂ is compressed from 1.2 to 1.0 Å, the outward radial force drops from about 59.65 to 20.10 eV/Å (about 66%) for both MACE-MPA-0 and the fine-tuned model, whereas unswitched universal ZBL rises from 85.01 to 189.80 eV/Å. That scale comparison is not enough to calibrate a correction. Before interpreting any displacement threshold, validate short-range repulsion, cell-size and time-step convergence, defect persistence, and independent directional statistics.

```json
{"exploratory": true, "md_validated": false, "irradiation_validated": false, "threshold_established": false}
```
