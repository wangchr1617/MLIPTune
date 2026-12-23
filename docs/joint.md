# From MACE fine-tuning to radiation damage simulations

[Read this tutorial in TDEkit](https://wangchr1617.github.io/TDEkit/joint/) · [Si₂ repulsion and Si64 comparisons](https://wangchr1617.github.io/MLIPTune/gallery/)

Use separate environments for model fitting and recoil dynamics. Only the exported potential and its manifest cross the boundary. See [MACE fitting](https://wangchr1617.github.io/MLIPTune/mace/) and [recoil job inputs](https://wangchr1617.github.io/TDEkit/tde-job/).

## Choose a checkpoint

Install MLIPTune with the mace extra. Group related trajectories before splitting. Fit a readout baseline on periodic Si with a single reference protocol. Compare per-atom energy, vector forces and, for an efs model, tensile stress on development data before authorizing independent evaluation. Record the selected checkpoint digest and head. Keep evaluation labels outside the training environment.

Screen each element pair with scan_dimers. Compare the outward radial force with the negative numerical energy derivative and a short-range reference. For the Si example below, stop high-energy use here. The remaining steps illustrate a low-energy interface test only.

## Transfer the potential

Set CANDIDATE to a trusted single-head checkpoint. Configure its trusted digest separately. Use a fresh output directory and an export environment with cuEquivariance.

```sh
python -m mlip_tune export-lammps --model "$CANDIDATE" --output inputs/model \
  --interface mliap --accelerator kokkos --dtype float64 --json
```

In a separate TDEkit environment with analysis dependencies, start from a complete Si single_recoil job saved as inputs/single.json. Keep its structure, reference lattice and thermal state files under inputs. Set LMP to a verified ML-IAP/Kokkos executable and ARTIFACT_SHA256 to the independently verified digest of the exported file, distinct from the native checkpoint digest.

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

Inspection checks files without running LAMMPS. Compare type order, units and atom IDs on static structures first. For a separately authorized low-energy run, use the same configuration with the standalone CLI, a fresh work directory and --trust-model-sha256 set to the artifact digest. Verify device execution in the engine log.

## Return candidates

Select a completed search record with export_feedback. Preserve the thermal seed, frame index and reason for selection. Transfer feedback.json and candidates.extxyz to quarantine_feedback with protected source digests. Review duplicates and provenance before requesting labels. Verification frames stay isolated.

## Recorded checks

**Software tested** — The two packages install independently. Inspection and candidate review need no shared Python process.

**Interface verified** — Archived release-candidate measurements compare native MACE and ML-IAP float64 on ideal diamond Si at 5.43 Å (A) and a small perturbation (B). Match forces by ID and convert configurational pressure to ASE tensile stress before comparing components.

| Si64 | ΔE (eV/atom) | max ‖ΔF‖ (eV/Å) | max abs(Δσ) (eV/Å³) |
| --- | ---: | ---: | ---: |
| A | 3.553 × 10⁻¹⁵ | 1.0275 × 10⁻¹⁴ | 8.736 × 10⁻¹⁰ |
| B | 8.882 × 10⁻¹⁶ | 1.9725 × 10⁻¹⁴ | 9.788 × 10⁻¹⁰ |

**Engine validated** — LAMMPS with Kokkos 5.2.1 ran on one RTX 5090. The Si64 [110] impulse used 1 eV and eight 0.125 fs steps. Nine frames covered 1 fs. A separate CPU run with Si SW used the same energy, direction and duration. Neither short run tests persistent damage.

**Physically validated** — No. Under compression from 1.2 to 1.0 Å in isolated Si₂, outward force fell from 59.65 to 20.10 eV/Å for both MACE-MPA-0 and the fine-tuned model (about 66%). Unswitched universal ZBL rises from 85.01 to 189.80 eV/Å. This scale comparison cannot calibrate a correction. Establish short-range behavior, size and time convergence, defect persistence and independent directional statistics before interpreting a threshold.

```json
{"exploratory": true, "md_validated": false, "irradiation_validated": false, "threshold_established": false}
```
