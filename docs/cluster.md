# Cluster jobs

Prepare and inspect your label pack locally before submitting it to a cluster queue. The batch-script generator supports both CP2K and VASP packs.

## Make a batch script

```sh
mlip-tune label prepare --run RUN
mlip-tune label script --bundle RUN/label-pack --scheduler slurm \
  --output RUN/label.slurm --cpus 8 --walltime 02:00:00
```

Pick `pbs` for OpenPBS or PBS Pro, `torque` for Torque, or `slurm` for Slurm. The command builds the script offline from the frozen label pack. In a CP2K pack, each array task invokes the bundled `run_case.sh` for one structure (a single-case pack generates a regular batch job instead). See [OpenPBS qsub](https://github.com/openpbs/openpbs/blob/master/doc/man1/qsub.1B), [Torque job arrays](https://docs.adaptivecomputing.com/torque/5-1-0/Content/topics/torque/2-jobs/multiJobSubmission.htm), and [Slurm job arrays](https://slurm.schedmd.com/job_array.html) for scheduler flags.

When copying to the compute host, keep the script and `label-pack/` in the same relative layout and submit from the script's directory. Each CP2K task starts one process with `OMP_NUM_THREADS` set from `--cpus`, looks up `cp2k.psmp` on `PATH`, and writes outputs to `labels/`. Override those defaults at generation time with `--executable` and `--results`, or at runtime via `MLIPTUNE_LABEL_PACK`, `MLIPTUNE_RESULTS`, and `MLIPTUNE_CP2K`.

Once jobs complete, copy the results directory back to the machine running MLIPTune and collect them:

```sh
mlip-tune label collect --run RUN --results RUN/labels
```

## VASP jobs

For a VASP pack, pass a site wrapper script that loads your VASP module and launches licensed `vasp_std`, using `--executable` at generation time or `MLIPTUNE_VASP` at submission. To relocate a single combined potential on the compute host, set `MLIPTUNE_VASP_POTCAR`; for per-element files, set `MLIPTUNE_VASP_ASSET_ROOT` to a directory containing `ELEMENT/POTCAR` for each species. The expected SHA-256 digest stays enforced after relocation.

Keep the frozen label pack separate from the output directory on the compute host. Return only result logs and input-hash receipts for collection, leaving licensed pseudopotentials on the cluster.
