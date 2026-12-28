# SevenNet backend

Install SevenNet 0.13.0 in a dedicated environment. Use a trusted local `.pth` file. For export, the operator sets `MLIPTUNE_TRUSTED_MODEL_SHA256` or a read-only `MLIPTUNE_TRUSTED_MODEL_ROOT` independently.

```sh
python -m pip install 'mlip-tune[sevennet]'
mlip-tune backends
mlip-tune export-model --backend sevennet --model tuned.pth --output native --interface ase
```

Set `backend = "sevennet"` and `task = "ef"` under `[model]`. For periodic stress fitting, select `efs` with tensile-positive ASE labels in eV/Å³, ordered xx, yy, zz, yz, xz, xy.

Under `[training]`, `profiles` defaults to `["readout"]`. Choose `last_interaction` to include the final message passing block, or `full` for all learnable parameters. The layer names and trainable fraction go to stderr before optimization. Committee members use independent `ensemble_seeds`.

The ASE bundle preserves the native checkpoint. The `mliap` target requires a matching LAMMPS Python package. The `e3gnn` target produces one TorchScript file. Each directory includes `export_manifest.json`. Qualify the exact model digest, engine, device and ensemble separately.

[SevenNet ASE interface](https://sevennet.readthedocs.io/en/stable/user_guide/ase_calculator.html) · [ML-IAP](https://sevennet.readthedocs.io/en/latest/user_guide/lammps_mliap.html) · [TorchScript](https://sevennet.readthedocs.io/en/latest/user_guide/lammps_torch.html)

## Fidelity and parallel layers

For a multi-fidelity checkpoint, set `model.modal` to the exact key in the checkpoint's modality map. Pass the same value with `--modal` to preparation and export. Single-fidelity inputs omit it. The training report distinguishes trainable and frozen modules, including modality-aware modules. Modal features can share weights across branches. Fine-tuning one branch does not establish the accuracy of the others. The saved checkpoint binds the selected branch.

```sh
mlip-tune export-model --backend sevennet --model tuned.pth --modal PBE \
  --interface e3gnn/parallel --output layers
```

Keep the `export_manifest.json` digest separately. Call `mlip_tune.integration.verify_parallel_export("layers", manifest_sha256)` before using a transferred directory. It contains one `deployed_parallel_<i>.pt` per message-passing layer, numbered from zero. The manifest binds their order, byte counts and SHA-256 digests to the model, elements, cutoff and fidelity.

With an independently tested MPI build of [SevenNet in LAMMPS](https://sevennet.readthedocs.io/en/latest/user_guide/lammps_torch.html), use `pair_style e3gnn/parallel` and `pair_coeff * * N layers Si` for one Si type. Replace N with the message-passing layer count. MPI ranks and GPU count follow the runtime allocation independently.
