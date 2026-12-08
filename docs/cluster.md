# Cluster jobs

Generate and inspect the label pack before submitting it on your site. The generator supports both CP2K and VASP packs.

## Make a batch script

```sh
mlip-tune label prepare --run RUN
mlip-tune label script --bundle RUN/label-pack --scheduler slurm \
  --output RUN/label.slurm --cpus 8 --walltime 02:00:00
```

Use `pbs` for OpenPBS or PBS Pro, `torque` for Torque, and `slurm` for Slurm. The command creates a script locally using the existing, frozen label pack. Each array task runs one CP2K case through the included `run_case.sh`. A one-case pack produces a regular batch job. [OpenPBS qsub](https://github.com/openpbs/openpbs/blob/master/doc/man1/qsub.1B), [Torque job arrays](https://docs.adaptivecomputing.com/torque/5-1-0/Content/topics/torque/2-jobs/multiJobSubmission.htm), [Slurm job arrays](https://slurm.schedmd.com/job_array.html)

Keep the script and pack in the same relative layout when copying them to the compute site. Submit from the directory containing the script. The script launches one CP2K process per case and sets `OMP_NUM_THREADS` from `--cpus`. It uses `cp2k.psmp` on `PATH` by default and writes to `labels/` under the submission directory. Use `--executable` for an absolute path or a site launcher on `PATH`, and `--results` to set a different output directory. At runtime, `MLIPTUNE_LABEL_PACK`, `MLIPTUNE_RESULTS`, and `MLIPTUNE_CP2K` can override these locations.

After the jobs finish, copy the results to the machine running MLIPTune and collect them.

```sh
mlip-tune label collect --run RUN --results RUN/labels
```

## VASP jobs

For a VASP pack, choose a site launcher that loads the VASP environment and
starts the site's licensed `vasp_std`. Use `--executable` when rendering, or
set `MLIPTUNE_VASP` at submission. Set `MLIPTUNE_VASP_POTCAR` to relocate a
single external asset on the compute host. With separate elements,
`MLIPTUNE_VASP_ASSET_ROOT` points to a directory containing
`ELEMENT/POTCAR` for each species. The expected SHA-256 remains fixed when
relocating the files.

On the compute host, keep the frozen label pack separate from the output
directory. Return the result logs and input-hash receipts for collection.
Keep licensed assets out of the job pack and result archive.
